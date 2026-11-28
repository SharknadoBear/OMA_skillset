program interp_probe
  use mod_prec, only: sp
  use mod_interp, only: interp_weights, interp_bilinear_p
  use mod_types, only: grid, kill_grid
  implicit none
  type(interp_weights), allocatable :: stencil
  type(grid), pointer :: temporary_grid
  real(sp), pointer :: raw(:,:), output(:)
  integer :: j
  allocate(stencil,raw(2,2),output(0:2))
  if (associated(stencil%n_index) .or. associated(stencil%n_cnt) .or. &
      associated(stencil%n_order) .or. associated(stencil%n_found)) stop 1
  allocate(stencil%ptw(2))
  raw=reshape([1._sp,3._sp,5._sp,7._sp],[2,2])
  do j=1,2
    stencil%ptw(j)%quad_num=reshape([1,2,1,2,1,1,2,2],[4,2])
    stencil%ptw(j)%weights=0._sp
    stencil%ptw(j)%weights(:,1)=0.25_sp
  end do
  stencil%ptw(2)%weights(:,1)=[0._sp,0._sp,0._sp,1._sp]
  output=-1._sp
  call interp_bilinear_p(raw,stencil,output)
  if (any(output/=[-1._sp,4._sp,7._sp])) stop 2
  allocate(stencil%n_order(1),stencil%n_index(2,1),stencil%n_cnt(2))
  stencil%n_order=[2]
  stencil%n_index=1
  stencil%n_cnt=1
  call interp_bilinear_p(raw,stencil,output)
  if (any(output/=[-1._sp,4._sp,4._sp])) stop 3
  allocate(temporary_grid)
  if (associated(temporary_grid%egid) .or. associated(temporary_grid%nlid_x)) stop 4
  allocate(temporary_grid%lon(2),temporary_grid%lat(2))
  call kill_grid(temporary_grid)
  if (associated(temporary_grid)) stop 5
  print '(a)', 'FVCOM_NESTING_GRID_TEARDOWN_PASS'
  print '(a)', 'FVCOM_WIND_INTERPOLATION_PASS unset_neighbors=0 unmasked=4,7 masked=4,4'
end program
