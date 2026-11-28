program marine_probe
  use mod_prec, only: sp, dp
  use mod_heatflux, only: heating_freshwater
  use eqs_of_state, only: jacket_mcdougall
  implicit none
  real(sp):: s(1,1),t(1,1),p(1,1),rho(1,1),wind,ta,ts,rh,press,sw,lw,lat,h,le,tau,ustar,dter
  real(sp):: zu,zt,zq,exchange(3)
  integer:: i
  s=35.5_sp;t=3._sp;p=500._sp
  call jacket_mcdougall(s,t,p,rho)
  write(*,'(a,es24.15)') 'DENS3_anomaly=',rho(1,1)
  if(abs(rho(1,1)-0.0503639165_sp)>2.e-5_sp) stop 1
  heating_freshwater=.false.
  do i=1,3
    wind=7._sp;ta=24._sp;rh=80._sp;press=100700._sp;lat=21.3_sp
    zu=10._sp;zt=2._sp;zq=2._sp;sw=500._sp;lw=395._sp;ts=22._sp+2._sp*i
    call coare26z(wind,zu,ta,zt,rh,zq,press,ts,lw,sw,tau,h,le,lat,ustar,dter)
    exchange(i)=le/(1000._sp*(2.501_sp-0.00237_sp*ts)*1.e6_sp)
    write(*,'(a,6es24.15)') 'SST,TAU,HSB,HLB,absorbed_SW,vapor=',ts,tau,h,le,0.945_sp*sw,exchange(i)
  end do
  if(.not.(exchange(3)<exchange(2).and.exchange(2)<exchange(1).and.exchange(1)<0._sp))stop 2
end program
