module marine_fast_pressure
  use mod_prec, only: sp
  implicit none
  private
  public :: prepare_fast_pressure, stage_fast_pressure
  real(sp), allocatable, save :: response(:,:,:), reference_eta(:), drho(:,:)
contains
  subroutine prepare_fast_pressure
    use all_vars, only: kb, kbm1,mt,nt,dt,dt1,et,nv,t1,s1,zz,zz1,dz1,grav_n,grav_e, &
          ramp,barotropic,baroclinic_pressure_gradient,sea_water_density_function,sw_dens3, &
          vx,yc,h,static_ssh_adj,tpi,deg2rad
    use mod_spherical, only: deltuy
    use mod_wd, only: iswetct,iswetc
    use marine_pressure_response, only: density_height_derivative,face_coefficients
    implicit none
    integer :: i,j,k,a,b
    real(sp) :: dpdh,edge(2,3),edge_depth(3),dlon,c(3,kbm1)
    if(barotropic.or.baroclinic_pressure_gradient/='sigma levels'.or.sea_water_density_function/=sw_dens3) &
         error stop "fast compressible mode requires active sigma pressure and DENS3"
    if(.not.allocated(response))allocate(response(2,3,nt),reference_eta(0:mt),drho(0:mt,kbm1))
    reference_eta=et
    do k=1,kbm1
       do i=1,mt
          dpdh=-grav_n(i)*1.025_sp*zz(i,k)*.01_sp
          drho(i,k)=density_height_derivative(s1(i,k),t1(i,k),dpdh*dt(i),dpdh)
       end do
    end do
    response=0._sp
    do i=1,nt
       if(iswetct(i)*iswetc(i)/=1.or.all(h(nv(i,1:3))<=static_ssh_adj))cycle
       do j=1,3
          a=nv(i,mod(j,3)+1)
          b=nv(i,mod(j+1,3)+1)
          edge_depth(j)=0.5_sp*(dt(a)+dt(b))
          edge(1,j)=-deltuy(i,j)
          dlon=vx(b)-vx(a)
          if(dlon>180._sp)dlon=dlon-360._sp
          if(dlon< -180._sp)dlon=dlon+360._sp
          edge(2,j)=dlon*tpi*cos(deg2rad*yc(i))
          c(j,:)=drho(nv(i,j),:)
       end do
       call face_coefficients(c,zz1(i,1:kbm1),dz1(i,1:kbm1),edge,edge_depth,dt1(i), &
                              grav_e(i)*ramp,response(:,:,i))
    end do
  end subroutine

  subroutine stage_fast_pressure(i,rx,ry)
    use all_vars, only: el,nv
    implicit none
    integer,intent(in) :: i
    real(sp),intent(inout) :: rx,ry
    integer :: j,id
    real(sp) :: change
    do j=1,3
       id=nv(i,j)
       change=el(id)-reference_eta(id)
       rx=rx+response(1,j,i)*change
       ry=ry+response(2,j,i)*change
    end do
  end subroutine
end module
