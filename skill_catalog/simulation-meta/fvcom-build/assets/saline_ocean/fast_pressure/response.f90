module marine_pressure_response
  use mod_prec, only: sp
  implicit none
  private
  public :: density_height_derivative, face_coefficients
contains
  pure elemental function density_height_derivative(sf,tf,pbar,dp_deta) result(value)
    real(sp), intent(in) :: sf,tf,pbar,dp_deta
    real(sp) :: value, sqrtSF, temp(10), bulk, bulk0, bulk1, bulk2, rho0
    ! Constants and polynomial terms below are inserted from the SHA-pinned
    ! native JACKET_MCDOUGALL_2D implementation by the diagnostic builder.
    ! [NATIVE_JMD_CONSTANTS]
    sqrtSF=sqrt(sf)
    ! [NATIVE_JMD_POLYNOMIAL]
    ! d(rho0 B/(B-p))/dp = rho0 (B0-p*p*B2)/(B-p)**2.
    value=1.e-3_sp*rho0*(bulk0-pbar*pbar*bulk2)/(bulk-pbar)**2*dp_deta
  end function

  pure subroutine face_coefficients(c,zc,dz,edge_vector,edge_depth,depth,g_ramp,coefficient)
    real(sp), intent(in) :: c(:,:),zc(:),dz(:),edge_vector(2,3),edge_depth(3),depth,g_ramp
    real(sp), intent(out) :: coefficient(2,3)
    real(sp) :: integral(3),vertical(3),edge_moment(3),column_moment(3),slope_vector(2)
    integer :: k,j
    ! BAROPG DRIJK1 and DRIJK2 for a unit height displacement at each
    ! triangle vertex. Node-to-element density is the three-node mean.
    integral=-zc(1)*c(:,1)
    vertical=0._sp
    edge_moment=dz(1)*integral
    column_moment=0._sp
    do k=2,size(zc)
       integral=integral+0.5_sp*(c(:,k-1)+c(:,k))*(zc(k-1)-zc(k))
       vertical=vertical+(zc(k-1)+zc(k))*(c(:,k)-c(:,k-1))/6._sp
       edge_moment=edge_moment+dz(k)*integral
       column_moment=column_moment+dz(k)*vertical
    end do
    slope_vector=matmul(edge_vector,edge_depth)
    do j=1,3
       ! Edge j is opposite vertex j. Its mean density has no contribution
       ! from that vertex. Surface perturbation is measured relative to ET.
       coefficient(:,j)=g_ramp*depth*(0.5_sp*depth*edge_moment(j)* &
           (edge_vector(:,mod(j,3)+1)+edge_vector(:,mod(j+1,3)+1))+column_moment(j)*slope_vector)
    end do
  end subroutine
end module
