!-----------------------------------------------------------------------
!         Unit tests for the BP symmetry functions module
!-----------------------------------------------------------------------
!+ This file is part of the AENET package.
!+
!+ Copyright (C) 2012-2026 Nongnuch Artrith and Alexander Urban
!+
!+ This Source Code Form is subject to the terms of the Mozilla Public
!+ License, v. 2.0. If a copy of the MPL was not distributed with this
!+ file, You can obtain one at http://mozilla.org/MPL/2.0/.
!+
!+ This program is distributed in the hope that it will be useful, but
!+ WITHOUT ANY WARRANTY; without even the implied warranty of
!+ MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
!+ Mozilla Public License, v. 2.0, for more details.
!+ ---------------------------------------------------------------------
!+ If you make use of AENET for your publication, please cite:
!+ [1] N. Artrith and A. Urban, Comput. Mater. Sci. 114 (2016) 135-150.
!+ [2] J. Behler and M. Parrinello, Phys. Rev. Lett. 98 (2007) 146401.
!+
!+ If you used the Chebyshev descriptor, please cite:
!+ [3] N. Artrith, A. Urban, and G. Ceder, PRB 96 (2017) 014112.
!-----------------------------------------------------------------------
! 2016-04-28 Alexander Urban (AU) and Nongnuch Artrith (NA)
!-----------------------------------------------------------------------
program test_sfbasis

  use io,       only: io_unlink
  use random,   only: random_init, random_final, random_integer
  use unittest, only: tst_new, tst_check_passed, tst_equal, &
                      tst_exit_nonzero_if_failed

  use symmfunc, only: sf_init,    &
                      sf_final,   &
                      sf_add_rad, &
                      sf_add_ang, &
                      sf_nG_type, &
                      sf_fingerprint

  use sfbasis, only: FingerprintBasis, &
                     new_SFBasis,      &
                     del_SFBasis,      &
                     sfb_eval,         &
                     sfb_set_version,  &
                     sfb_get_version,  &
                     aenet_sfb_ver,    &
                     SFB_VERSION_MIN,  &
                     SFB_VERSION_MAX,  &
                     SFB_VERSION_DEFAULT

  implicit none

  character(len=128) :: arg
  integer            :: n_args

  n_args = command_argument_count()

  if (n_args == 0) then
     ! Run all tests if no argument is given
     call test_setup()
     call test_fcc_rotation()
     call test_derivatives()
     call test_versions()
  else
     call get_command_argument(1, arg)
     select case (trim(arg))
     case ("list")
        write(*, *) "test_setup"
        write(*, *) "test_fcc_rotation"
        write(*, *) "test_derivatives"
        write(*, *) "test_versions"
     case ("test_setup")
        call test_setup()
     case ("test_fcc_rotation")
        call test_fcc_rotation()
     case ("test_derivatives")
        call test_derivatives()
     case ("test_versions")
        call test_versions()
     case default
        write(*, *) "Unknown test: '", trim(arg), "'"
        stop 1
     end select
  end if

  call tst_exit_nonzero_if_failed()

contains

  subroutine test_setup()

    implicit none

    type(FingerprintBasis) :: sfb
    logical                :: has_passed

    integer, parameter          :: radial_order = 10
    integer, parameter          :: angular_order = 10
    double precision, parameter :: radial_Rc = 6.0d0
    double precision, parameter :: angular_Rc = 4.0d0

    call tst_new("FingerprintBasis Test 1: set-up")

    has_passed = .true.

    sfb = new_SFBasis(3, ["H ", "O ", "Ti"], radial_order, angular_order, &
                      radial_Rc, angular_Rc)

    has_passed = (has_passed .and. tst_equal(sfb%r_order, radial_order))
    has_passed = (has_passed .and. tst_equal(sfb%a_order, angular_order))
    has_passed = (has_passed .and. tst_equal(sfb%r_Rc, radial_Rc))
    has_passed = (has_passed .and. tst_equal(sfb%a_Rc, angular_Rc))

    call del_SFBasis(sfb)

    call tst_check_passed(has_passed)

  end subroutine test_setup

  !--------------------------------------------------------------------!

  subroutine test_fcc_rotation()

    implicit none

    integer, parameter :: NMAX = 1000
    integer, parameter :: GMAX = 100

    integer                             :: nG
    double precision                    :: Rc
    double precision                    :: alat
    double precision, dimension(3,3)    :: avec
    double precision, dimension(3,NMAX) :: X
    double precision, dimension(3)      :: Xi
    integer,          dimension(NMAX)   :: types
    double precision, dimension(GMAX)   :: G1, G2
    double precision, dimension(3,GMAX)      :: dGi1, dGi2
    double precision, dimension(3,GMAX,NMAX) :: dGj1, dGj2
    integer                             :: nx

    type(FingerprintBasis) :: sfb

    integer, parameter          :: radial_order = 10
    integer, parameter          :: angular_order = 10
    double precision, parameter :: radial_Rc = 6.0d0
    double precision, parameter :: angular_Rc = 4.0d0

    double precision :: ax
    double precision, dimension(3,3) :: R

    logical :: has_passed

    call tst_new("FingerprintBasis Test 2: FCC rotation")
    has_passed = .true.

    sfb = new_SFBasis(3, ["H ", "O ", "Ti"], radial_order, angular_order, &
                      radial_Rc, angular_Rc)

    nG = sfb%N

    ! (1) FCC normal orientation

    Rc = 6.0d0

    alat = 2.5d0
    avec(1:3,1) = (/ 0.0d0, 0.5d0, 0.5d0 /)*alat
    avec(1:3,2) = (/ 0.5d0, 0.0d0, 0.5d0 /)*alat
    avec(1:3,3) = (/ 0.5d0, 0.5d0, 0.0d0 /)*alat
    Xi(1:3) = (/ 0.0d0, 0.0d0, 0.0d0 /)
    nx = NMAX
    call get_coo(Rc, avec, Xi, nx, X)
    types(1:nx/2)    = 1
    types(nx/2+1:nx) = 2

    Xi = Xi + (/ 0.1d0, 0.0d0, 0.0d0 /)
    call sfb_eval(sfb, 1, Xi, nx, types, X, nG, G1(1:nG), &
                  dGi1(1:3,1:nG), dGj1(1:3,1:nG,1:nx))

    ! (2) FCC rotated by 45 degrees around x axis and translated

    ax = sqrt(0.5d0)
    R(1:3,1) = (/ 1.0d0, 0.0d0, 0.0d0 /)
    R(1:3,2) = (/ 0.0d0,    ax,    ax /)
    R(1:3,3) = (/ 0.0d0,   -ax,    ax /)

    avec = matmul(R, avec)

    ! translation:
    Xi(1:3) = (/ 0.2d0, 0.4d0, 0.6d0 /)
    nx = NMAX
    call get_coo(Rc, avec, Xi, nx, X)

    ! we can only look at the x-axis:
    Xi = Xi + (/ 0.1d0, 0.0d0, 0.0d0 /)
    call sfb_eval(sfb, 1, Xi, nx, types, X, nG, G2(1:nG), &
                  dGi2(1:3,1:nG), dGj2(1:3,1:nG,1:nx))

    ! (3) check whether both structures gave the same results

    has_passed = (has_passed .and. tst_equal(G1(1:nG), G2(1:nG), prec=1.0d-6))
    ! derivatives: only x direction has to be equal, since that is the
    !              axis we rotated about
    ! write(*,*) (G1(i), G2(i), abs(G1(i)-G2(i)), i=1, nG)
    has_passed = (has_passed .and. tst_equal(&
                  dGi1(1,1:nG), dGi2(1,1:nG), prec=1.0d-6))
    has_passed = (has_passed .and. tst_equal(&
                  dGj1(1,1:nG,1:nx), dGj2(1,1:nG,1:nx), prec=1.0d-6))

    call del_SFBasis(sfb)
    call tst_check_passed(has_passed)

  end subroutine test_fcc_rotation

  !----------------- check basis function derivatives -----------------!

  subroutine test_derivatives()

    implicit none

    integer, parameter :: NMAX = 1000
    integer, parameter :: GMAX = 100

    integer                             :: ntypes, nG
    double precision                    :: Rc
    double precision                    :: alat
    double precision, dimension(3,3)    :: avec
    double precision, dimension(3,NMAX) :: X
    double precision, dimension(3)      :: Xi
    integer,          dimension(NMAX)   :: types
    double precision, dimension(GMAX)   :: G0, G1, G2
    double precision, dimension(3,GMAX)      :: dGi0, dGi1
    double precision, dimension(3,GMAX,NMAX) :: dGj0, dGj1
    integer                             :: nx

    type(FingerprintBasis) :: sfb

    integer, parameter          :: radial_order = 10
    integer, parameter          :: angular_order = 10
    double precision, parameter :: radial_Rc = 6.0d0
    double precision, parameter :: angular_Rc = 6.0d0

    double precision :: ax
    double precision, dimension(3,3) :: R

    double precision :: d
    double precision, dimension(3,3) :: dd
    integer :: i, j, iat

    logical :: has_passed

    call tst_new("FingerprintBasis Test 3: derivatives")
    has_passed = .true.

    sfb = new_SFBasis(1, ["H "], radial_order, angular_order, &
                      radial_Rc, angular_Rc)

    nG = sfb%N

    ! rotated FCC basis
    alat = 2.0d0
    avec(1:3,1) = (/ 0.0d0, 0.5d0, 0.5d0 /)*alat
    avec(1:3,2) = (/ 0.5d0, 0.0d0, 0.5d0 /)*alat
    avec(1:3,3) = (/ 0.5d0, 0.5d0, 0.0d0 /)*alat
    ax = sqrt(0.3d0)
    R(1:3,1) = (/ 1.0d0, 0.0d0, 0.0d0 /)
    R(1:3,2) = (/ 0.0d0,    ax,    ax /)
    R(1:3,3) = (/ 0.0d0,   -ax,    ax /)
    avec = matmul(R, avec)
    ax = sqrt(0.7d0)
    R(1:3,1) = (/    ax, 0.0d0,    ax /)
    R(1:3,2) = (/ 0.0d0, 1.0d0, 0.0d0 /)
    R(1:3,3) = (/   -ax, 0.0d0,    ax /)
    avec = matmul(R, avec)

    ! translation
    Xi(1:3) = (/ 0.2d0, 0.4d0, 0.6d0 /)
    nx = NMAX
    Rc = 6.0d0
    call get_coo(Rc, avec, Xi, nx, X)

    types(1:nx/2)    = 1
    types(nx/2+1:nx) = 2
    Xi = Xi + (/ 0.1d0, -0.3d0, 0.2d0 /)
    call sfb_eval(sfb, 1, Xi, nx, types, X, nG, G0(1:nG), &
                  dGi0(1:3,1:nG), dGj0(1:3,1:nG,1:nx))

    ! numerical derivatives wrt. central atom
    d = 0.0001d0
    dd(1,:) = [d, 0.0d0, 0.0d0]
    dd(2,:) = [0.0d0, d, 0.0d0]
    dd(3,:) = [0.0d0, 0.0d0, d]
    do i = 1, 3
       Xi = Xi - dd(i,:)
       call sfb_eval(sfb, 1, Xi, nx, types, X, nG, G1(1:nG))
       Xi = Xi + 2.0d0*dd(i,:)
       call sfb_eval(sfb, 1, Xi, nx, types, X, nG, G2(1:nG))
       Xi = Xi - dd(i,:)
       dGi1(i,1:nG) = (G2(1:nG) - G1(1:nG))/(2.0d0*d)
    end do

    has_passed = tst_equal(dGi0(:,1:nG), dGi1(:,1:nG), tol=1.0d-3, prec=0.03d0)
    if (.not. has_passed) then
       open(99, file='TEST_DERIVATIVES_I', status='replace', action='write')
       do i = 1, nG
          write(99, '(12(1x,ES15.8))') dGi0(:,i), dGi1(:,i), &
               dGi0(:,i) - dGi1(:,i), abs(dGi0(:,i) - dGi1(:,i))/abs(dGi1(:,i))
       end do
       close(99)
    end if

    ! numerical derivatives wrt. other atoms
    call random_init()
    check_j : do j = 1, 10
       iat = random_integer(nx)
       do i = 1, 3
          X(:,iat) = X(:,iat) - dd(i,:)
          call sfb_eval(sfb, 1, Xi, nx, types, X, nG, G1(1:nG))
          X(:,iat) = X(:,iat) + 2.0d0*dd(i,:)
          call sfb_eval(sfb, 1, Xi, nx, types, X, nG, G2(1:nG))
          X(:,iat) = X(:,iat) - dd(i,:)
          dGj1(i,1:nG,iat) = (G2(1:nG) - G1(1:nG))/(2.0d0*d)
       end do
       has_passed = tst_equal(&
            dGj0(:,1:nG,iat), dGj1(:,1:nG,iat), tol=1.0d-4, prec=0.01d0)
       if (.not. has_passed) then
          open(99, file='TEST_DERIVATIVES_J', status='replace', action='write')
          do i = 1, nG
             write(99, '(12(1x,ES15.8))') dGj0(:,i,iat), dGj1(:,i,iat), &
                  dGj0(:,i,iat) - dGj1(:,i,iat), &
                  abs(dGj0(:,i,iat) - dGj1(:,i,iat))/abs(dGj1(:,i,iat))
          end do
          close(99)
          exit check_j
       end if
    end do check_j
    call random_final()

    call tst_check_passed(has_passed)

    call sf_final()

  end subroutine test_derivatives

  !--------------------------------------------------------------------!
  ! descriptor versions (aenet-lammps): version handling, derivatives, !
  ! smooth cutoff, and that version 0 equals the default descriptor    !
  !--------------------------------------------------------------------!

  subroutine test_versions()

    implicit none

    integer, parameter :: NMAX = 1000
    integer, parameter :: GMAX = 100

    integer                             :: nG, nx, ver, stat
    double precision, dimension(3,3)    :: avec, R
    double precision, dimension(3,NMAX) :: X
    double precision, dimension(3)      :: Xi, Xi0
    integer,          dimension(NMAX)   :: types
    double precision, dimension(GMAX)   :: G0, G1, G2, Gdef, Gv1
    double precision, dimension(3,GMAX)      :: dGi0, dGi1
    double precision, dimension(3,GMAX,NMAX) :: dGj0
    double precision, dimension(3,GMAX)      :: dGj1
    double precision, dimension(3,2)    :: X2
    integer,          dimension(2)      :: t2
    double precision :: ax, d, rcut
    double precision, dimension(3,3) :: dd
    integer :: i, iat
    logical :: ok, all_ok

    type(FingerprintBasis) :: sfb

    integer, parameter          :: radial_order = 8
    integer, parameter          :: angular_order = 6
    double precision, parameter :: radial_Rc = 6.0d0
    double precision, parameter :: angular_Rc = 5.0d0

    call tst_new("FingerprintBasis Test 4: descriptor versions")
    all_ok = .true.

    ! default is version 0
    all_ok = all_ok .and. (sfb_get_version() == SFB_VERSION_DEFAULT)
    all_ok = all_ok .and. (SFB_VERSION_DEFAULT == 0)

    ! invalid versions are rejected and leave the setting unchanged
    call sfb_set_version(SFB_VERSION_MAX + 1, stat)
    all_ok = all_ok .and. (stat /= 0) .and. (sfb_get_version() == 0)
    call sfb_set_version(SFB_VERSION_MIN - 1, stat)
    all_ok = all_ok .and. (stat /= 0) .and. (sfb_get_version() == 0)

    ! distorted FCC environment (as in test_derivatives)
    avec(1:3,1) = (/ 0.0d0, 0.5d0, 0.5d0 /)*2.0d0
    avec(1:3,2) = (/ 0.5d0, 0.0d0, 0.5d0 /)*2.0d0
    avec(1:3,3) = (/ 0.5d0, 0.5d0, 0.0d0 /)*2.0d0
    ax = sqrt(0.3d0)
    R(1:3,1) = (/ 1.0d0, 0.0d0, 0.0d0 /)
    R(1:3,2) = (/ 0.0d0,    ax,    ax /)
    R(1:3,3) = (/ 0.0d0,   -ax,    ax /)
    avec = matmul(R, avec)
    Xi0(1:3) = (/ 0.2d0, 0.4d0, 0.6d0 /)
    nx = NMAX
    call get_coo(6.0d0, avec, Xi0, nx, X)
    types(1:nx/2)    = 1
    types(nx/2+1:nx) = 2
    Xi0 = Xi0 + (/ 0.1d0, -0.3d0, 0.2d0 /)

    ! reference: descriptor without explicitly setting a version
    sfb = new_SFBasis(2, ["H ", "He"], radial_order, angular_order, &
                      radial_Rc, angular_Rc)
    nG = sfb%N
    call sfb_eval(sfb, 1, Xi0, nx, types, X, nG, Gdef(1:nG))
    call del_SFBasis(sfb)

    d = 1.0d-4
    dd(1,:) = [d, 0.0d0, 0.0d0]
    dd(2,:) = [0.0d0, d, 0.0d0]
    dd(3,:) = [0.0d0, 0.0d0, d]

    versions : do ver = SFB_VERSION_MIN, SFB_VERSION_MAX
       call sfb_set_version(ver, stat)
       ok = (stat == 0) .and. (sfb_get_version() == ver)
       sfb = new_SFBasis(2, ["H ", "He"], radial_order, angular_order, &
                         radial_Rc, angular_Rc)
       Xi = Xi0
       call sfb_eval(sfb, 1, Xi, nx, types, X, nG, G0(1:nG), &
                     dGi0(1:3,1:nG), dGj0(1:3,1:nG,1:nx))

       if (ver == 0) ok = ok .and. tst_equal(G0(1:nG), Gdef(1:nG))
       if (ver == 1) Gv1(1:nG) = G0(1:nG)
       if (ver /= 0) ok = ok .and. (maxval(abs(G0(1:nG) - Gdef(1:nG))) > 1.0d-6)

       ! central atom
       do i = 1, 3
          Xi = Xi0 - dd(i,:)
          call sfb_eval(sfb, 1, Xi, nx, types, X, nG, G1(1:nG))
          Xi = Xi0 + dd(i,:)
          call sfb_eval(sfb, 1, Xi, nx, types, X, nG, G2(1:nG))
          dGi1(i,1:nG) = (G2(1:nG) - G1(1:nG))/(2.0d0*d)
       end do
       Xi = Xi0
       ok = ok .and. tst_equal(dGi0(:,1:nG), dGi1(:,1:nG), tol=1.0d-5, prec=1.0d-4)

       ! a deterministic selection of neighbor atoms
       do iat = 7, nx, 97
          do i = 1, 3
             X(:,iat) = X(:,iat) - dd(i,:)
             call sfb_eval(sfb, 1, Xi, nx, types, X, nG, G1(1:nG))
             X(:,iat) = X(:,iat) + 2.0d0*dd(i,:)
             call sfb_eval(sfb, 1, Xi, nx, types, X, nG, G2(1:nG))
             X(:,iat) = X(:,iat) - dd(i,:)
             dGj1(i,1:nG) = (G2(1:nG) - G1(1:nG))/(2.0d0*d)
          end do
          ok = ok .and. tst_equal(dGj0(:,1:nG,iat), dGj1(:,1:nG), &
                                  tol=1.0d-5, prec=1.0d-4)
       end do

       ! smooth cutoff: neighbors just inside the cutoff contribute
       ! (almost) nothing
       t2 = [1, 2]
       rcut = radial_Rc - 1.0d-7
       X2(:,1) = [rcut, 0.0d0, 0.0d0]
       X2(:,2) = [0.0d0, rcut, 0.0d0]
       call sfb_eval(sfb, 1, [0.0d0, 0.0d0, 0.0d0], 2, t2, X2, nG, G1(1:nG))
       ok = ok .and. (maxval(abs(G1(1:nG))) < 1.0d-8)
       rcut = angular_Rc - 1.0d-7
       X2(:,1) = [rcut, 0.0d0, 0.0d0]
       X2(:,2) = [0.0d0, rcut, 0.0d0]
       call sfb_eval(sfb, 1, [0.0d0, 0.0d0, 0.0d0], 2, t2, X2, nG, G1(1:nG))
       ok = ok .and. (maxval(abs(G1(sfb%a_i1:sfb%a_f1))) < 1.0d-8) &
               .and. (maxval(abs(G1(sfb%a_i2:sfb%a_f2))) < 1.0d-8)

       call del_SFBasis(sfb)
       if (.not. ok) write(*,'(1x,"version ",I0," failed")') ver
       all_ok = all_ok .and. ok
    end do versions

    ! a C host sets the bind(C) variable directly (pair_style aenet);
    ! the setting must take effect when the basis is created
    call sfb_set_version(0)
    aenet_sfb_ver = 1
    sfb = new_SFBasis(2, ["H ", "He"], radial_order, angular_order, &
                      radial_Rc, angular_Rc)
    call sfb_eval(sfb, 1, Xi0, nx, types, X, nG, G0(1:nG))
    all_ok = all_ok .and. tst_equal(G0(1:nG), Gv1(1:nG))
    call del_SFBasis(sfb)

    ! restore default
    call sfb_set_version(SFB_VERSION_DEFAULT)

    call tst_check_passed(all_ok)

  end subroutine test_versions

  !------------ auxiliary routine to generate coordinates -------------!

  subroutine get_coo(Rc, avec, X0, nx, X)

    implicit none

    double precision,                  intent(in)    :: Rc
    double precision, dimension(3,3),  intent(in)    :: avec
    double precision, dimension(3),    intent(inout) :: X0
    integer,                           intent(inout) :: nx
    double precision, dimension(3,nx), intent(inout) :: X

    integer                        :: ix, iy, iz
    double precision               :: d2, Rc2
    double precision, dimension(3) :: t
    integer                        :: ipt
    logical                        :: nextx

    Rc2 = Rc*Rc
    ipt = 0

    ! convert X0 to cartesian coordinates:
    X0(:) = X0(1)*avec(:,1) + X0(2)*avec(:,2) + X0(3)*avec(:,3)

    iz = 0
    zloop : do
       iy = 0
       yloop : do
          ix = 0
          xloop : do

             nextx = .false.
             if (all((/ix,iy,iz/) == 0)) then
                ix = ix + 1
                cycle xloop
             end if

             t(:) = dble((/ix, iy, iz/))
             t(:) = t(1)*avec(:,1) + t(2)*avec(:,2) + t(3)*avec(:,3)
             d2 = sum(t*t)
             if (d2 < Rc2) then
                ipt = ipt + 1
                X(:,ipt) = X0(:) + t(:)
                if (iz /= 0) then
                   ipt = ipt + 1
                   X(:,ipt) = X0(:) - t(:)
                end if
                nextx = .true.
             end if

             if (ix /= 0)  then

                t(:) = dble((/-ix, iy, iz/))
                t(:) = t(1)*avec(:,1) + t(2)*avec(:,2) + t(3)*avec(:,3)
                d2 = sum(t*t)
                if (d2 < Rc2) then
                   ipt = ipt + 1
                   X(:,ipt) = X0(:) + t(:)
                   if (iz /= 0) then
                      ipt = ipt + 1
                      X(:,ipt) = X0(:) - t(:)
                   end if
                   nextx = .true.
                end if

                if (iy /= 0) then
                   t(:) = dble((/ix, -iy, iz/))
                   t(:) = t(1)*avec(:,1) + t(2)*avec(:,2) + t(3)*avec(:,3)
                   d2 = sum(t*t)
                   if (d2 < Rc2) then
                      ipt = ipt + 1
                      X(:,ipt) = X0(:) + t(:)
                      if (iz /= 0) then
                         ipt = ipt + 1
                         X(:,ipt) = X0(:) - t(:)
                      end if
                      nextx = .true.
                   end if
                   t(:) = dble((/-ix, -iy, iz/))
                   t(:) = t(1)*avec(:,1) + t(2)*avec(:,2) + t(3)*avec(:,3)
                   d2 = sum(t*t)
                   if (d2 < Rc2) then
                      ipt = ipt + 1
                      X(:,ipt) = X0(:) + t(:)
                      if (iz /= 0) then
                         ipt = ipt + 1
                         X(:,ipt) = X0(:) - t(:)
                      end if
                      nextx = .true.
                   end if
                end if ! iy /= 0

             else ! ix == 0

                if (iy /= 0) then
                   t(:) = dble((/ix, -iy, iz/))
                   t(:) = t(1)*avec(:,1) + t(2)*avec(:,2) + t(3)*avec(:,3)
                   d2 = sum(t*t)
                   if (d2 < Rc2) then
                      ipt = ipt + 1
                      X(:,ipt) = X0(:) + t(:)
                      if (iz /= 0) then
                         ipt = ipt + 1
                         X(:,ipt) = X0(:) - t(:)
                      end if
                      nextx = .true.
                   end if
                end if ! iy /= 0

             end if ! ix /= 0

             if (.not. nextx) exit xloop
             ix = ix + 1
          end do xloop
          if (ix == 0) exit yloop
          iy = iy + 1
       end do yloop
       if (iy == 0) exit zloop
       iz = iz + 1
    end do zloop

    nx = ipt

  end subroutine get_coo

end program test_sfbasis
