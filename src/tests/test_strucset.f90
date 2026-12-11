!-----------------------------------------------------------------------
!   Unit tests for per-structure training settings (strucsettings.f90)
!-----------------------------------------------------------------------
!+ This file is part of the AENET package.
!+
!+ Copyright (C) 2012-2026 Nongnuch Artrith and Alexander Urban
!+
!+ This Source Code Form is subject to the terms of the Mozilla Public
!+ License, v. 2.0. If a copy of the MPL was not distributed with this
!+ file, You can obtain one at http://mozilla.org/MPL/2.0/.
!-----------------------------------------------------------------------
program test_strucset

  use io,        only: io_unit, io_unlink, io_readnext
  use unittest,  only: tst_new, tst_check_passed, &
                       tst_exit_nonzero_if_failed
  use strucset,  only: StrucSettings, load_StrucSettings, &
                       del_StrucSettings, ss_resolve, ss_glob_match, &
                       TARGET_TOTAL, TARGET_ATOMIC

  implicit none

  call test_glob()
  call test_resolve()
  call test_invalid()
  call test_readnext_path()

  call tst_exit_nonzero_if_failed()

contains

  subroutine test_glob()

    implicit none

    logical :: ok

    call tst_new("Structure settings Test 1: glob patterns")

    ok = ss_glob_match('*', 'abc')                          .and. &
         ss_glob_match('a*c', 'abc')                        .and. &
         ss_glob_match('a*c', 'ac')                         .and. &
         ss_glob_match('a?c', 'abc')                        .and. &
         (.not. ss_glob_match('a?c', 'ac'))                 .and. &
         ss_glob_match('xsf/*/s*.xsf', 'xsf/amo/s001.xsf')  .and. &
         ss_glob_match('*.xsf', 'dir/sub/s001.xsf')         .and. &
         (.not. ss_glob_match('*.xsf', 's001.xsf.bak'))     .and. &
         ss_glob_match('*a*b*', 'xxaxxbxx')                 .and. &
         (.not. ss_glob_match('*a*b', 'xxaxxbxx'))          .and. &
         ss_glob_match('**', '')                            .and. &
         (.not. ss_glob_match('abc', 'abcd'))

    call tst_check_passed(ok)

  end subroutine test_glob

  !--------------------------------------------------------------------!

  subroutine test_resolve()

    implicit none

    character(len=*), parameter :: fname = 'TEST_STRUCSET.dat'
    type(StrucSettings) :: ss
    integer             :: u, stat, t, n
    double precision    :: w
    logical             :: ok

    call tst_new("Structure settings Test 2: rules and precedence")

    u = io_unit()
    open(u, file=fname, status='replace', action='write')
    write(u,'(A)') '# comment line'
    write(u,'(A)') 'amorphous/*          target=atomic  weight=2.0'
    write(u,'(A)') './amorphous/a017.xsf weight=0.5   ! later rule wins'
    write(u,'(A)') '*_vac.xsf            5.0'
    write(u,'(A)') 'bulk01.xsf           atomic'
    write(u,'(A)') 'never/matches.xsf    total'
    close(u)

    ss = load_StrucSettings(fname, stat)
    ok = (stat == 0) .and. ss%init .and. (ss%nEntries == 5)

    ! wildcard on full path
    t = TARGET_TOTAL; w = 1.0d0
    call ss_resolve(ss, '../data/amorphous/a001.xsf', t, w, n)
    ! pattern has a '/' -> full-path match; '../data/...' does not match
    ok = ok .and. (t == TARGET_TOTAL) .and. (w == 1.0d0) .and. (n == 0)

    t = TARGET_TOTAL; w = 1.0d0
    call ss_resolve(ss, './amorphous/a001.xsf', t, w, n)
    ok = ok .and. (t == TARGET_ATOMIC) .and. (w == 2.0d0) .and. (n == 1)

    ! exact rule after wildcard rule: weight overridden, target kept
    t = TARGET_TOTAL; w = 1.0d0
    call ss_resolve(ss, 'amorphous/a017.xsf', t, w, n)
    ok = ok .and. (t == TARGET_ATOMIC) .and. (w == 0.5d0) .and. (n == 2)

    ! pattern without '/' matches the file name in any directory
    t = TARGET_TOTAL; w = 1.0d0
    call ss_resolve(ss, 'x/y/bulk01.xsf', t, w, n)
    ok = ok .and. (t == TARGET_ATOMIC) .and. (w == 1.0d0) .and. (n == 1)

    t = TARGET_ATOMIC; w = 1.0d0
    call ss_resolve(ss, 'amorphous/b_vac.xsf', t, w, n)
    ok = ok .and. (t == TARGET_ATOMIC) .and. (w == 5.0d0) .and. (n == 2)

    ! no rule: defaults are kept
    t = TARGET_ATOMIC; w = 3.0d0
    call ss_resolve(ss, 'other.xsf', t, w, n)
    ok = ok .and. (t == TARGET_ATOMIC) .and. (w == 3.0d0) .and. (n == 0)

    ! match statistics (used to warn about unused rules)
    ok = ok .and. (ss%nmatch(1) == 3) .and. (ss%nmatch(5) == 0)

    call del_StrucSettings(ss)
    call io_unlink(fname)

    call tst_check_passed(ok)

  end subroutine test_resolve

  !--------------------------------------------------------------------!

  subroutine test_invalid()

    implicit none

    character(len=*), parameter :: fname = 'TEST_STRUCSET_BAD.dat'
    type(StrucSettings) :: ss
    integer             :: u, stat
    logical             :: ok

    call tst_new("Structure settings Test 3: invalid input")

    u = io_unit()
    open(u, file=fname, status='replace', action='write')
    write(u,'(A)') 'a.xsf  target=forces'
    close(u)
    ss = load_StrucSettings(fname, stat)
    ok = (stat /= 0) .and. (.not. ss%init)
    call del_StrucSettings(ss)

    open(u, file=fname, status='replace', action='write')
    write(u,'(A)') 'a.xsf  weight=-1.0'
    close(u)
    ss = load_StrucSettings(fname, stat)
    ok = ok .and. (stat /= 0) .and. (.not. ss%init)
    call del_StrucSettings(ss)

    ss = load_StrucSettings('DOES_NOT_EXIST.dat', stat)
    ok = ok .and. (stat /= 0) .and. (.not. ss%init)

    call io_unlink(fname)

    call tst_check_passed(ok)

  end subroutine test_invalid

  !--------------------------------------------------------------------!

  subroutine test_readnext_path()

    ! keyword values such as STRUCTURE_SETTINGS ../dir/file must keep
    ! the '/' characters (list-directed input stops at '/')

    implicit none

    character(len=128) :: tok1, tok2, tok3
    integer            :: ipos
    logical            :: ok

    call tst_new("Structure settings Test 4: path tokens")

    ipos = 1
    call io_readnext("STRUCTURE_SETTINGS  ../data/set.dat  'a b'", ipos, tok1)
    call io_readnext("STRUCTURE_SETTINGS  ../data/set.dat  'a b'", ipos, tok2)
    call io_readnext("STRUCTURE_SETTINGS  ../data/set.dat  'a b'", ipos, tok3)
    ok = (trim(tok1) == 'STRUCTURE_SETTINGS') .and. &
         (trim(tok2) == '../data/set.dat') .and. (trim(tok3) == 'a b')

    call tst_check_passed(ok)

  end subroutine test_readnext_path

end program test_strucset
