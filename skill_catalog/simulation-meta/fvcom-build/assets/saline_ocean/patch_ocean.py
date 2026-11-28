"""Apply the saline COARE26Z water/heat coupling to verified FVCOM_MP sources."""
from pathlib import Path
import argparse
import hashlib
import json
import re

PIN = {
    "mod_types.F": "2e2a9c33672d33afa438243885d5833b32022188edd505f254e1bf862f10f541",
    "mod_interp.F": "5df4217e11aad213f4b40ae3e976f74695bbfd6dc1dc4ca38de5f6b63443e7ce",
    "mod_force.F": "4ce9f2c29423fdabf39808eb62b966b92e8b0500a6c3e8b4dedd8c1c26c840ba",
    "bcond_gcn.F": "f9aed6b8110b936605cb0eb4dcce0049fda130ec50d8db4b38aff1cf7bf698f1",
    "mod_nesting.F": "f3960fc2b6fc681c7cba14335f1ba47a56a4382e9b483fadb364f6ea848d81ea",
    "vdif_ts.F": "7457c52cff30d1d285f0e2c13543514bf7dcd45a9cd757b69fda5ef38197f3ee",
    "external_step.F": "de99ba32e4935c0763710df23f24505060059ff9e462181e19985afdd44c811d",
    "internal_step.F": "4d84acb776c8d61f1a5d975730a9fb84af76ef70fda3a219858306183958f5a3",
}
MACRO = "SALINE_COARE_NEST"


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def insert(text, marker, lines):
    if text.count(marker) != 1:
        raise ValueError(f"incorrect source anchor {marker!r}")
    return text.replace(marker, marker + "\n# if defined (" + MACRO + ")\n" + lines + "\n# endif")


def interpolation(text):
    # The no-mask setup has no neighbor fallback. ASSOCIATED is defined only
    # for pointers with defined association status, including after INTENT(OUT).
    start = text.index("  TYPE INTERP_WEIGHTS\n")
    stop = text.index("  END TYPE INTERP_WEIGHTS", start)
    declarations = text[start:stop]
    for field in ("N_INDEX(:,:)", "N_CNT(:)", "N_ORDER(:)", "N_FOUND(:)"):
        old = "INTEGER, POINTER :: " + field + "\n"
        if declarations.count(old) != 1:
            raise ValueError("Unexpected neighbor pointer " + field)
        declarations = declarations.replace(old, old.rstrip() + " => NULL()\n")
    return text[:start] + declarations + text[stop:]


def grid_pointers(text):
    # LOAD_GRID_TYPE owns selected coordinate arrays. KILL_GRID also considers
    # partition/neighbor arrays which this short-lived global grid never owns.
    start = text.index("  TYPE GRID\n")
    stop = text.index("  END TYPE GRID", start)
    section = text[start:stop]
    pattern = r"(?im)^([ \t]*(?:INTEGER|REAL\(SP\))\s*,\s*POINTER\s*::\s*([a-z_0-9]+)\([:,]+\))"
    initialized = {name.upper() for _,name in re.findall(pattern,section)}
    expected = set("EGID NGID ELID NLID EGID_X NGID_X ELID_X NLID_X NV XM YM LON LAT XMC YMC LONC LATC NBE NBSN NBVE H Z ZZ H1 Z1 ZZ1".split())
    if initialized != expected:
        raise ValueError("Unexpected GRID pointer ownership declaration")
    return text[:start] + re.sub(pattern,r"\1 => NULL()",section) + text[stop:]


def surface(text):
    start = text.index("  SUBROUTINE UPDATE_HEAT_CALCULATED(")
    stop = text.index("  END SUBROUTINE UPDATE_HEAT_CALCULATED", start)
    routine = text[start:stop]
    # This pin aliases the exchange pressure and the hydrodynamic output in PA_AIR.
    # A private copy preserves the independently supplied MSLP on every substep.
    new = insert(routine, "    REAL(SP) :: WDS\n".rstrip(),
                 "    REAL(SP) :: PA_AIR(0:MT) ! local pressure used only in this exchange calculation")
    marker = "    IF(WIND_TYPE /= 'speed')CALL FATAL_ERROR"
    pos = new.index(marker)
    new = new[:pos] + "# if defined ("+MACRO+")\n" + """    IF(HEATING_FRESHWATER .OR. COARE_VERSION/='COARE26Z' .OR. &
         ZUU/=10._SP .OR. ZTT/=2._SP .OR. ZQQ/=2._SP) &
         CALL FATAL_ERROR("Saline marine heat requires COARE26Z, 10/2/2 m")
""" + "# endif\n" + new[pos:]
    # Both the seawater skin algorithm and the flux supplied to VDIF_TS use the
    # same absorbed fraction, once each on their respective paths.
    pattern = (r"(?m)^(\s*)HEAT_NET\(I\)\s*=\s*DLW_AIR\(I\)\+DSW_AIR\(I\)"
               r"\+HSB\+HLB\+ulw_airf[^\n]*\n\s*HEAT_SWV\(I\)\s*=\s*DSW_AIR\(I\)")
    def change(match):
        return ("# if defined ("+MACRO+")\n             HEAT_SWV(I) = 0.945_SP*DSW_AIR(I)\n"
                "             HEAT_NET(I) = DLW_AIR(I)+HEAT_SWV(I)+HSB+HLB+ulw_airf\n"
                "# else\n"+match[0]+"\n# endif")
    new, count = re.subn(pattern, change, new)
    if count != 6:
        raise ValueError(f"expected the two COARE branches at each of three inputs, got {count}")
    return text[:start] + new + text[stop:]


def meteorology(text):
    text = insert(text, "   IMPLICIT NONE", "   REAL(SP), ALLOCATABLE, SAVE :: marine_vapor(:)")
    at = "         CALL UPDATE_PRECIPITATION(IntTime,Qprec,Qevap)"
    text = insert(text, at, """         IF (.NOT.HEATING_CALCULATE_ON .OR. ANY(Qevap(1:M)/=0._SP)) &
             CALL FATAL_ERROR("Marine coupling requires raw rain and zero prescribed evap")
         IF (.NOT.ALLOCATED(marine_vapor)) ALLOCATE(marine_vapor(0:MT))
         marine_vapor = 0._SP
         WHERE (ISWETN(1:MT)==1)
           marine_vapor(1:MT) = HLAT_WATTS(1:MT)/(1000._SP*(2.501_SP-0.00237_SP*T1(1:MT,1))*1.e6_SP)
         END WHERE
         IF(PAR)CALL AEXCHANGE(NC,MYID,NPROCS,marine_vapor)
         CALL MARINE_VAPOR_BUDGET(Qprec,marine_vapor)
         Qprec = Qprec + MAX(marine_vapor,0._SP)
         Qevap = MIN(marine_vapor,0._SP)""")
    return insert(text, "         CALL UPDATE_PRECIPITATION(ExtTime,Qprec2,Qevap2)", """         IF (.NOT.ALLOCATED(marine_vapor) .OR. ANY(Qevap2(1:M)/=0._SP)) &
             CALL FATAL_ERROR("External marine freshwater split requires internal signed vapor")
         Qprec2 = Qprec2 + MAX(marine_vapor,0._SP)
         Qevap2 = MIN(marine_vapor,0._SP)""")


def nesting(text):
    # Increment ledgers use native dual-volume weights on owned primary nodes,
    # correcting the shared-primary duplication used by THIS solver.
    text = insert(text, "  LOGICAL, PRIVATE :: NEED_INIT_NEST = .TRUE.",
                  "  LOGICAL :: marine_accepted_eta = .FALSE.")
    start = text.index("  SUBROUTINE SET_VAR(NOW,UA,VA,EL,U,V,S1,T1,HYW, &")
    stop = text.index("  END SUBROUTINE SET_VAR", start)
    section = text[start:stop]
    section = section.replace("    IMPLICIT NONE","""    USE ALL_VARS, ONLY: ART1, D, DZ, IINT, M, DTI
    USE MOD_WD, ONLY: ISWETN
    IMPLICIT NONE""",1)
    section = insert(section, "    TYPE(TIME) :: TDIFF", """    REAL(DP), ALLOCATABLE,SAVE :: primary_weight(:)
    REAL(DP), SAVE :: change(5)=0._DP
    REAL(DP) :: node_area, increment, old_el, old_scalar(KBM1)
    INTEGER, SAVE :: ledger=0
    INTEGER :: jj
    CHARACTER(64) :: ledger_name""")
    section = insert(section,"    IF(DBG_SET(DBG_SBR)) WRITE(IPT,*) \"START SET_VAR (NESTING)\"", """    IF(.NOT.ALLOCATED(primary_weight))THEN
      ALLOCATE(primary_weight(0:M))
      primary_weight=1._DP
      DO jj=1,NBN
        IF(BN_LOC(jj)<=M) primary_weight(BN_LOC(jj))=1._DP/REAL(BN_MLT(jj),DP)
      END DO
      WRITE(ledger_name,'("nest_updates_rank_",I5.5,".dat")') MYID
      OPEN(NEWUNIT=ledger,FILE=TRIM(ledger_name),STATUS="new",ACTION="write")
    END IF""")
    for field, target, pos in [("EL","EL_NEST",1),("S1","S1_NEST",2),("T1","T1_NEST",3)]:
        marker = "          EL(I_TMP) =" if field == "EL" else "          "+field+"(I_TMP,:) ="
        # Whitespace differs between the three native branches.
        line = next(l for l in section.splitlines() if l.lstrip().startswith(marker.strip()))
        old = "old_el=EL(I_TMP)" if pos==1 else f"old_scalar={field}(I_TMP,1:KBM1)"
        delta = "EL(I_TMP)-old_el" if pos==1 else f"D(I_TMP)*SUM(DZ(I_TMP,1:KBM1)*({field}(I_TMP,1:KBM1)-old_scalar))"
        code = (f"         IF(I_TMP<=M .AND. ISWETN(I_TMP)==1)THEN\n"
                f"           node_area=primary_weight(I_TMP)*ART1(I_TMP)\n"
                f"           increment=node_area*({delta})\n"
                f"           change({pos})=change({pos})+increment\n")
        if pos==1:
            code += """           IF(marine_accepted_eta)THEN
             IF(ISONB(I_TMP)==2)THEN
               change(4)=change(4)+increment
             ELSE
               change(5)=change(5)+increment
             END IF
           END IF
"""
        section=section.replace(line,"# if defined ("+MACRO+")\n         "+old+"\n# endif\n"+line+
                                "\n# if defined ("+MACRO+")\n"+code+"         END IF\n# endif")
    end="    IF(DBG_SET(DBG_SBR)) WRITE(IPT,*) \"END SET_NOW (NESTING)\""
    section=insert(section,end,"""    IF(PRESENT(S1) .AND. MOD(IINT,MAX(1,NINT(3600._DP/DTI)))==0)THEN
      WRITE(ledger,'(3I18,5ES26.16)') IINT,NOW%MJD,NOW%MuSOD,change
      FLUSH(ledger)
    END IF""")
    return text[:start] + section + text[stop:]


def external(text):
    anchor = "        CALL SET_VAR(ExtTime,EL=ELF)"
    if text.count(anchor)!=1: raise ValueError("external elevation call mismatch")
    text = text.replace(anchor,"# if defined ("+MACRO+")\n        marine_accepted_eta=(K==4)\n# endif\n"+anchor)
    at=text.index("UARD_OBCN(I)=UARD_OBCN(I)+TMP/FLOAT(ISPLIT)")
    finish=text.index("END IF",text.index("END DO",at))+len("END IF")
    return text[:finish]+"\n# if defined ("+MACRO+")\n      IF(K==4) CALL MARINE_EXTERNAL_BUDGET\n# endif"+text[finish:]


def heat_ledger(text):
    anchor = "  CASE(2)\n\n     SWRADF"
    if text.count(anchor) != 1:
        raise ValueError("VDIF_TS radiation anchor mismatch")
    body = Path(__file__).with_name("marine_heat_ledger.F").read_text()
    return text.replace(anchor, "# if defined ("+MACRO+")\n     CALL MARINE_HEAT_LEDGER(WFSURF,RAD(:,KB))\n# endif\n"+anchor)+"\n"+body


def scalar_stages(text):
    lines=text.splitlines(keepends=True)
    for number,letter in enumerate(("T","S"),1):
        old,advanced=letter+"1",letter+"F1"
        def call(stage,field=None,depth="DTFA",wet="ISWETN"):
            return f"     CALL MARINE_SCALAR_STAGE({number},{stage},{field or advanced},{depth},{wet})\n"
        anchors=[
            ("CALL ADV_"+letter,call(1,old,"DT","ISWETNT"),call(2)),
            ("IF(SCALAR_POSITIVITY_CONTROL) CALL FCT_"+letter,call(3),call(4)),
            (f"IF(PAR)CALL AEXCHANGE(NC,MYID,NPROCS,{advanced})",call(5),call(6)),
            (f"CALL BCOND_TS({number})","",call(7)),
            (f"{old} = {advanced}","",call(8,old,"D"))]
        for anchor,before,after in anchors:
            ids=[i for i,line in enumerate(lines) if line.split("!",1)[0].strip()==anchor]
            if len(ids)!=1:raise ValueError("nonunique scalar-stage anchor: "+anchor)
            i=ids[0]
            def gate(fragment):
                return ("# if defined ("+MACRO+")\n"+fragment+"# endif\n") if fragment else ""
            lines[i]=gate(before)+lines[i]+gate(after)
    return "".join(lines)


def apply(root, receipt):
    result = {}
    changes = {}
    for name, transform in (("mod_types.F",grid_pointers),("mod_interp.F",interpolation),("mod_force.F",surface),("bcond_gcn.F",meteorology),
                            ("mod_nesting.F",nesting),("vdif_ts.F",heat_ledger),("external_step.F",external),
                            ("internal_step.F",scalar_stages)):
        path = root/name
        raw = path.read_bytes()
        # The site's prerequisite logical-comparison portability patch precedes this workflow.
        # Local packaging replays on the original archive; native compilation uses its locked derivative.
        allowed={PIN[name]}
        if name=="internal_step.F":
            allowed.add("7f6e41e51186c3cb8586d138957fefa07bee146a481f8a088ca72d935b98d1b9")
        if name=="mod_interp.F":
            allowed.add("618bd153fbfe63766f218ee885356701f440d7a657a82507e775fe980f34e6a7")
        if digest(raw) not in allowed:
            raise ValueError("unqualified FVCOM_MP source "+name)
        out = transform(raw.decode("latin1")).encode("latin1")
        changes[path] = out
        result[name] = {"before": digest(raw), "after": digest(out)}
    if receipt.exists():
        raise FileExistsError(receipt)
    for path, out in changes.items():
        path.write_bytes(out)
    receipt.write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("receipt",type=Path)
    args=parser.parse_args()
    apply(args.source,args.receipt)
