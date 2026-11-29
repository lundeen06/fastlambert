module fat_c_adapter
use iso_c_binding, only: c_double,c_int
use kind_module, only: wp
use lambert_module, only: solve_lambert_gooding,solve_lambert_izzo
use gooding_fixed_module, only: solve_lambert_gooding_fixed
implicit none
contains
function fat_gooding(r1,r2,tof,long_way,v1,v2) result(status) bind(C,name='fat_gooding')
real(c_double),intent(in) :: r1(3),r2(3)
real(c_double),value :: tof
integer(c_int),value :: long_way
real(c_double),intent(out) :: v1(3),v2(3)
integer(c_int) :: status
real(wp),allocatable :: a(:,:),b(:,:)
logical :: ok
v1=0;v2=0;status=1
call solve_lambert_gooding(r1,r2,tof,1.0_wp,long_way/=0,0,a,b,ok)
if (.not.ok) return
if (.not.allocated(a).or..not.allocated(b)) return
if (size(a,2)/=1.or.size(b,2)/=1) return
v1=a(:,1);v2=b(:,1);status=0
end function
function fat_gooding_fixed(r1,r2,tof,long_way,v1,v2) result(status) bind(C,name='fat_gooding_fixed')
real(c_double),intent(in) :: r1(3),r2(3)
real(c_double),value :: tof
integer(c_int),value :: long_way
real(c_double),intent(out) :: v1(3),v2(3)
integer(c_int) :: status
real(wp) :: a(3,1),b(3,1)
logical :: ok
v1=0;v2=0;status=1
call solve_lambert_gooding_fixed(r1,r2,tof,1.0_wp,long_way/=0,a,b,ok)
if (.not.ok) return
v1=a(:,1);v2=b(:,1);status=0
end function
function fat_izzo(r1,r2,tof,long_way,v1,v2) result(status) bind(C,name='fat_izzo')
real(c_double),intent(in) :: r1(3),r2(3)
real(c_double),value :: tof
integer(c_int),value :: long_way
real(c_double),intent(out) :: v1(3),v2(3)
integer(c_int) :: status
real(wp),allocatable :: a(:,:),b(:,:)
logical :: ok
v1=0;v2=0;status=1
call solve_lambert_izzo(r1,r2,tof,1.0_wp,long_way/=0,0,a,b,ok)
if (.not.ok) return
if (.not.allocated(a).or..not.allocated(b)) return
if (size(a,2)/=1.or.size(b,2)/=1) return
v1=a(:,1);v2=b(:,1);status=0
end function
end module
