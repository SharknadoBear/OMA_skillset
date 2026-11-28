program native_pressure_probe
  use all_vars, only: n,nt,m,mt,kb,kbm1,t1,s1,zz,zz1,dz1,grav_n,grav_e,ramp,d,dt,dt1,et,el,nv, &
        vx,yc,h,nbe,rho1,rho,rmean1,rmean,drhox,drhoy,static_ssh_adj,sea_water_density_function, &
        sw_dens3,barotropic,baroclinic_pressure_gradient,n2e3d,sp
  use mod_wd, only: iswetct,iswetc
  use mod_spherical, only: deltuy
  use mod_northpole, only: node_northpole
  use eqs_of_state, only: dens3
  use marine_fast_pressure, only: prepare_fast_pressure,stage_fast_pressure
  implicit none
  integer :: i,j,k,run
  real(sp),parameter :: step=.25_sp
  real(sp) :: direction(0:3),native0(2),nativep(2),nativem(2),slope(2),analytic(2),err,scale
  n=1;nt=1;m=3;mt=3;kb=61;kbm1=60
  allocate(t1(0:mt,kb),s1(0:mt,kb),zz(0:mt,kb),zz1(0:nt,kb),dz1(0:nt,kb),grav_n(0:mt),grav_e(0:nt))
  allocate(d(0:mt),dt(0:mt),dt1(0:nt),et(0:mt),el(0:mt),nv(0:nt,3),nbe(0:nt,3),vx(0:mt),yc(0:nt),h(0:mt),deltuy(nt,3))
  allocate(rho1(0:mt,kb),rmean1(0:mt,kb),rho(0:nt,kb),rmean(0:nt,kb),drhox(0:nt,kb),drhoy(0:nt,kb))
  allocate(iswetct(0:nt),iswetc(0:nt))
  node_northpole=0
  sea_water_density_function=sw_dens3;barotropic=.false.;baroclinic_pressure_gradient="sigma levels"
  static_ssh_adj=0._sp;grav_e=9.79_sp;grav_n=9.79_sp;iswetct=1;iswetc=1
  nbe=0;nv=0;nv(1,:)=[1,2,3];yc=22._sp
  vx=[200._sp,200._sp,200.011_sp,200.003_sp]
  deltuy(1,:)=[400._sp,-900._sp,500._sp]
  ramp=1._sp
  do run=1,3
    et=[0._sp,.16_sp,.05_sp,.11_sp]
    t1=20._sp;s1=35._sp
    h=5600._sp
    if(run==2)then
       h=[0._sp,150._sp,4000._sp,3000._sp]
       ramp=.64_sp
       do i=1,3
         do k=1,kbm1
           t1(i,k)=25._sp-18._sp*k/kbm1+i*.06_sp
           s1(i,k)=34.5_sp+1.25_sp*k/kbm1-i*.02_sp
         end do
       end do
    end if
    if(run==3)iswetct(1)=0
    dt=h+et;dt1=sum(dt(1:3))/3._sp;el=et
    do k=1,kbm1
       zz(:,k)=-(k-.5_sp)/kbm1
       if(run==2)zz(2,k)=zz(2,k)+.012_sp*sin(6.2831853_sp*(k-.5_sp)/kbm1)
       zz1(:,k)=sum(zz(1:3,k))/3._sp
       dz1(:,k)=1._sp/kbm1
    end do
    zz(:,kb)=-1._sp;zz1(:,kb)=-1._sp;dz1(:,kb)=0._sp
    rmean1=0._sp;rmean=0._sp;direction=0._sp
    call evaluation(0._sp,native0)
    rmean1=rho1;rmean=rho
    call prepare_fast_pressure
    analytic=[1._sp,-1._sp]
    call stage_fast_pressure(1,analytic(1),analytic(2))
    if(any(analytic/=[1._sp,-1._sp]))error stop "nonzero correction at native anchor"
    do j=1,4
       direction=0._sp
       if(j<4)then
         direction(j)=1._sp
       else
         direction(1:3)=[1.7_sp,-.25_sp,.66_sp]
       end if
       call evaluation(step,nativep);call evaluation(-step,nativem)
       slope=(nativep-nativem)/(2._sp*step)
       el=et+direction
       analytic=0._sp;call stage_fast_pressure(1,analytic(1),analytic(2))
       err=maxval(abs(analytic-slope));scale=max(1._sp,maxval(abs(slope)))
       write(*,'(A,2I4,5ES20.10)')"NATIVE_CENTRAL_DIFF ",run,j,slope,analytic,err/scale
       if(err>1.e-6_sp*scale)error stop "analytic correction differs from true EOS and BAROPG"
    end do
  end do
  print *,"FVCOM_MARINE_FAST_PRESSURE_PASS"
contains
  subroutine evaluation(offset,q)
    real(sp),intent(in)::offset
    real(sp),intent(out)::q(2)
    d=dt+offset*direction
    call dens3
    call baropg
    q=[sum(drhox(1,1:kbm1)),sum(drhoy(1,1:kbm1))]
  end subroutine
end program
