# if defined (SALINE_COARE_NEST)
subroutine marine_heat_ledger(water_heat,bed_light)
  use all_vars, only: m,dp,dti,iint,art1,t1,qprec,qevap,hsens_watts,hlat_watts, &
                      lwrad_watts,swrad_watts,wtsurf_watts
  use lims, only: myid
  use mod_par, only: nbn,bn_mlt,bn_loc
  use mod_wd, only: iswetn
  implicit none
  real(dp),intent(in)::water_heat(m),bed_light(m)
  real(dp),save::acc(11)=0._dp
  real(dp),allocatable,save::area(:)
  real(dp)::w(m),step
  real(dp),parameter::rho_cp=1023._dp*4217.4_dp
  integer,save::unit=0,ticks=0
  integer::j
  character(64)::name
  if(.not.allocated(area))then
    allocate(area(m))
    area=art1(1:m)
    do j=1,nbn
      if(bn_loc(j)<=m) area(bn_loc(j))=area(bn_loc(j))/real(bn_mlt(j),dp)
    end do
    write(name,'("marine_surface_rank_",i5.5,".dat")')myid
    open(newunit=unit,file=trim(name),status="new",action="write")
  end if
  step=real(dti,dp)
  w=area*iswetn(1:m)*step
  ticks=ticks+1
  acc(1)=acc(1)+sum(w)
  acc(2)=acc(2)+sum(w*hsens_watts(1:m))
  acc(3)=acc(3)+sum(w*hlat_watts(1:m))
  acc(4)=acc(4)+sum(w*lwrad_watts(1:m))
  acc(5)=acc(5)+sum(w*swrad_watts(1:m))
  acc(6)=acc(6)+sum(w*wtsurf_watts(1:m))
  acc(7)=acc(7)-sum(w*rho_cp*water_heat)
  acc(8)=acc(8)-sum(w*rho_cp*bed_light)
  acc(9)=acc(9)+sum(w*qprec(1:m))
  acc(10)=acc(10)+sum(w*qevap(1:m))
  acc(11)=acc(11)+sum(w*rho_cp*t1(1:m,1)*(qprec(1:m)+qevap(1:m))*(1000._dp/1023._dp))
  if(mod(ticks,max(1,nint(3600._dp/step)))==0)then
    write(unit,'(2i12,11es26.16)')ticks,iint,acc
    flush(unit)
  end if
end subroutine marine_heat_ledger

subroutine marine_external_budget
  use all_vars, only: m,dp,dte,iint,art1,qprec2,qevap2,elf,elrk,rofvros
  use control, only: precipitation_on
  use mod_obcs, only: iobcn,i_obc_n,xflux_obcn
  use lims, only: myid
  use mod_par, only: nbn,bn_mlt,bn_loc
  use mod_wd, only: iswetn
  implicit none
  real(dp),save :: accum(3)=0._dp
  real(dp),allocatable,save :: ownership(:)
  real(dp) :: flow,water
  integer,save :: ticks=0,unit=0
  integer :: i,j
  character(64)::name
  if(.not.allocated(ownership))then
    allocate(ownership(m))
    ownership=1._dp
    do j=1,nbn
      if(bn_loc(j)<=m) ownership(bn_loc(j))=1._dp/real(bn_mlt(j),dp)
    end do
    write(name,'("marine_external_rank_",i5.5,".dat")')myid
    open(newunit=unit,file=trim(name),status="new",action="write")
  end if
  do i=1,iobcn
    j=i_obc_n(i)
    if(j>m)cycle
    flow=-(elf(j)-elrk(j))*art1(j)/dte-xflux_obcn(i)
    accum(1)=accum(1)+ownership(j)*flow*dte
  end do
  if(precipitation_on)then
    do j=1,m
      water=ownership(j)*dte*art1(j)*rofvros*(qprec2(j)+qevap2(j))
      accum(2)=accum(2)+water
      if(iswetn(j)==1) accum(3)=accum(3)+water
    end do
  end if
  ticks=ticks+1
  if(mod(ticks,max(1,nint(3600._dp/dte)))==0)then
    write(unit,'(2i12,3es26.16)')ticks,iint,accum
    flush(unit)
  end if
end subroutine marine_external_budget

subroutine marine_vapor_budget(rain,vapor)
  use all_vars, only: m,mt,dp,sp,dti,iint,art1,t1,hlat_watts
  use mod_wd, only: iswetn
  use lims, only: myid
  use mod_par, only: nbn,bn_mlt,bn_loc
  implicit none
  real(sp),intent(in) :: rain(0:mt),vapor(0:mt)
  real(dp),save :: accum(5)=0._dp
  real(dp),allocatable,save :: area(:)
  integer,save :: ticks=0,unit=0,last_tick=-1
  real(dp) :: w,lv
  integer :: j
  character(64)::name
  if(last_tick==iint)return
  last_tick=iint
  if(.not.allocated(area))then
    allocate(area(m))
    area=art1(1:m)
    do j=1,nbn
      if(bn_loc(j)<=m) area(bn_loc(j))=area(bn_loc(j))/real(bn_mlt(j),dp)
    end do
    write(name,'("marine_vapor_rank_",i5.5,".dat")')myid
    open(newunit=unit,file=trim(name),status="new",action="write")
    ! The first call is the initialization exchange at the startup instant.
    return
  end if
  do j=1,m
    if(iswetn(j)/=1)cycle
    w=area(j)*dti
    lv=(2.501_dp-0.00237_dp*t1(j,1))*1.e6_dp
    accum(1)=accum(1)+w*rain(j)
    accum(2)=accum(2)+w*max(real(vapor(j),dp),0._dp)
    accum(3)=accum(3)+w*min(real(vapor(j),dp),0._dp)
    accum(4)=accum(4)+w*1000._dp*lv*vapor(j)
    accum(5)=accum(5)+w*hlat_watts(j)
  end do
  ticks=ticks+1
  if(mod(ticks,max(1,nint(3600._dp/dti)))==0)then
    write(unit,'(2i12,5es26.16)')ticks,iint,accum
    flush(unit)
  end if
end subroutine marine_vapor_budget

subroutine marine_scalar_stage(tracer,stage,field,depth,wet)
  use all_vars, only: m,mt,kb,kbm1,dz,art1,sp,dp,dti,iint
  use mod_par, only: nbn,bn_mlt,bn_loc
  use lims, only: myid
  implicit none
  integer,intent(in)::tracer,stage,wet(0:mt)
  real(sp),intent(in)::field(0:mt,kb),depth(0:mt)
  integer,save::unit(2)=0,ticks(2)=0
  real(dp),save::initial(2)=0._dp,previous(2)=0._dp,acc(8,2)=0._dp
  real(dp),allocatable,save::area(:)
  real(dp)::volume(m),inventory
  integer::i,k
  character(64)::filename
  if(.not.allocated(area))then
    allocate(area(m))
    area=art1(1:m)
    do i=1,nbn
      if(bn_loc(i)<=m) area(bn_loc(i))=area(bn_loc(i))/real(bn_mlt(i),dp)
    end do
  end if
  if(unit(tracer)==0)then
    write(filename,'("marine_tracer_",i1,"_rank_",i5.5,".dat")')tracer,myid
    open(newunit=unit(tracer),file=trim(filename),status="new",action="write")
  end if
  volume=area*depth(1:m)*wet(1:m)
  inventory=0._dp
  do k=1,kbm1
    inventory=inventory+sum(volume*dz(1:m,k)*field(1:m,k))
  end do
  if(stage==1)then
    if(ticks(tracer)==0)then
      initial(tracer)=inventory
      previous(tracer)=inventory
    end if
    ticks(tracer)=ticks(tracer)+1
  end if
  acc(stage,tracer)=acc(stage,tracer)+(inventory-previous(tracer))
  previous(tracer)=inventory
  if(stage==8.and.mod(ticks(tracer),max(1,nint(3600._dp/dti)))==0)then
    write(unit(tracer),'(2i12,11es26.16)')ticks(tracer),iint,sum(volume),initial(tracer),inventory,acc(:,tracer)
    flush(unit(tracer))
  end if
end subroutine marine_scalar_stage
# endif
