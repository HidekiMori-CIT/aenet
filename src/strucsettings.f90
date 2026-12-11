!-----------------------------------------------------------------------
!  strucsettings.f90 - per-structure training settings (target, weight)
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
!-----------------------------------------------------------------------
!
! Reads the file given by the STRUCTURE_SETTINGS keyword of train.x
! and resolves, for every structure of the training set, the energy
! target (total or atomic energies) and the weight of the structure in
! the loss function.
!
! File format (one rule per line; '#' and '!' start comments):
!
!   <pattern>  [target=total|atomic]  [weight=<w>]
!
! The shorthands `total'/`atomic' (also `t'/`a') and a bare number
! (the weight) may be used instead of key=value pairs.
!
! <pattern> is compared with the path of the structure file as it is
! stored in the training set (i.e., as listed in generate.in; a leading
! "./" is ignored).  Patterns containing a '/' are matched against the
! full path, patterns without '/' against the file name only.  The
! wildcards '*' (any sequence, including '/') and '?' (one character)
! are supported.  All matching lines are applied in file order, so a
! later line overrides the fields set by an earlier one.  Fields that
! are not set by any matching line keep the defaults (ENERGY_TARGET
! of train.in and weight 1).
!
! Example:
!
!   # all amorphous structures: atomic energies, double weight
!   amorphous/*         target=atomic  weight=2.0
!   # but this one only with half weight
!   amorphous/a017.xsf  weight=0.5
!   *_vacancy.xsf       5.0
!
!-----------------------------------------------------------------------

module strucset

  use aeio, only: PATHLEN, LINELEN

  use io,   only: io_lower, io_unit

  use, intrinsic :: iso_fortran_env, only: iostat_end

  implicit none
  private
  save

  public :: load_StrucSettings, &
            del_StrucSettings,  &
            ss_resolve,         &
            ss_glob_match,      &
            ss_normalize_path,  &
            ss_target_name,     &
            ss_target_id

  !------------------------- target identifiers -----------------------!
  integer, parameter, public :: TARGET_UNSET  = -1
  integer, parameter, public :: TARGET_TOTAL  =  0
  integer, parameter, public :: TARGET_ATOMIC =  1

  type, public :: StrucSettings
     logical                                              :: init = .false.
     character(len=PATHLEN)                               :: file
     integer                                              :: nEntries = 0
     character(len=PATHLEN), dimension(:),   allocatable  :: pattern
     logical,                dimension(:),   allocatable  :: wild
     logical,                dimension(:),   allocatable  :: fullpath
     integer,                dimension(:),   allocatable  :: target
     logical,                dimension(:),   allocatable  :: has_weight
     double precision,       dimension(:),   allocatable  :: weight
     integer,                dimension(:),   allocatable  :: nmatch
     ! hash table for patterns without wildcards
     integer                                              :: nBuckets = 0
     integer,                dimension(:),   allocatable  :: head
     integer,                dimension(:),   allocatable  :: next
     ! list of patterns with wildcards
     integer                                              :: nWild = 0
     integer,                dimension(:),   allocatable  :: iwild
  end type StrucSettings

contains

  !--------------------------------------------------------------------!
  !                       load settings from file                      !
  !--------------------------------------------------------------------!

  function load_StrucSettings(file, stat) result(ss)

    implicit none

    character(len=*), intent(in)  :: file
    integer,          intent(out) :: stat
    type(StrucSettings)           :: ss

    integer                :: u, ios, nlines, iline, ie, ipos, n
    character(len=LINELEN) :: line
    character(len=PATHLEN) :: token
    logical                :: fexists

    stat = 0
    ss%file = trim(file)

    inquire(file=trim(file), exist=fexists)
    if (.not. fexists) then
       write(0,*) "Error: structure settings file not found: ", trim(file)
       stat = 1
       return
    end if

    u = io_unit()
    open(u, file=trim(file), status='old', action='read', iostat=ios)
    if (ios /= 0) then
       write(0,*) "Error: cannot open structure settings file: ", trim(file)
       stat = 1
       return
    end if

    ! first pass: count rules
    nlines = 0
    do
       read(u, '(A)', iostat=ios) line
       if (ios == iostat_end) exit
       if (ios /= 0) then
          write(0,*) "Error: cannot read structure settings file: ", &
                     trim(file)
          close(u)
          stat = 1
          return
       end if
       call strip_comment(line)
       if (len_trim(line) > 0) nlines = nlines + 1
    end do
    rewind(u)
    if (nlines == 0) write(*,*) "Warning: no rules in structure settings file ", &
                                trim(file)

    ss%nEntries = nlines
    allocate(ss%pattern(nlines), ss%wild(nlines), ss%fullpath(nlines), &
             ss%target(nlines), ss%has_weight(nlines), ss%weight(nlines), &
             ss%nmatch(nlines), ss%next(nlines), ss%iwild(nlines))
    ss%target(:)     = TARGET_UNSET
    ss%has_weight(:) = .false.
    ss%weight(:)     = 1.0d0
    ss%nmatch(:)     = 0
    ss%next(:)       = 0
    ss%nWild         = 0

    ! second pass: parse rules
    ie = 0
    iline = 0
    do
       read(u, '(A)', iostat=ios) line
       if (ios /= 0) exit
       iline = iline + 1
       call strip_comment(line)
       if (len_trim(line) == 0) cycle
       ie = ie + 1
       ipos = 1
       call next_token(line, ipos, token)
       ss%pattern(ie)  = ss_normalize_path(token)
       ss%wild(ie)     = (scan(ss%pattern(ie), '*?') > 0)
       ss%fullpath(ie) = (index(ss%pattern(ie), '/') > 0)
       do
          call next_token(line, ipos, token)
          if (len_trim(token) == 0) exit
          call parse_field(token, ss, ie, ios)
          if (ios /= 0) then
             write(0,'(1x,"Error: invalid entry `",A,"'' in line ",I0,' // &
                  '" of ",A)') trim(token), iline, trim(file)
             stat = 2
          end if
       end do
       if (ss%has_weight(ie) .and. (ss%weight(ie) < 0.0d0)) then
          write(0,'(1x,"Error: negative weight in line ",I0," of ",A)') &
               iline, trim(file)
          stat = 2
       end if
    end do
    close(u)

    ! hash table for exact names; list of wildcard patterns
    n = max(16, 2*nlines)
    ss%nBuckets = n
    allocate(ss%head(0:n-1))
    ss%head(:) = 0
    ! insert in reverse order so that each chain is in file order
    do ie = ss%nEntries, 1, -1
       if (ss%wild(ie)) cycle
       ipos = string_hash(ss%pattern(ie), n)
       ss%next(ie) = ss%head(ipos)
       ss%head(ipos) = ie
    end do
    do ie = 1, ss%nEntries
       if (ss%wild(ie)) then
          ss%nWild = ss%nWild + 1
          ss%iwild(ss%nWild) = ie
       end if
    end do

    ss%init = (stat == 0)

  end function load_StrucSettings

  !--------------------------------------------------------------------!

  subroutine del_StrucSettings(ss)

    implicit none

    type(StrucSettings), intent(inout) :: ss

    if (allocated(ss%pattern)) deallocate(ss%pattern, ss%wild, &
         ss%fullpath, ss%target, ss%has_weight, ss%weight, ss%nmatch, &
         ss%next, ss%iwild)
    if (allocated(ss%head)) deallocate(ss%head)
    ss%nEntries = 0
    ss%nWild    = 0
    ss%nBuckets = 0
    ss%init     = .false.

  end subroutine del_StrucSettings

  !--------------------------------------------------------------------!
  !        settings for one structure (identified by its path)        !
  !--------------------------------------------------------------------!

  subroutine ss_resolve(ss, path, target, weight, nrules)

    implicit none

    !------------------------------------------------------------------!
    ! ss        settings                                               !
    ! path      path of the structure file as stored in training set   !
    ! target    on input: default target; on output: resolved target   !
    ! weight    on input: default weight; on output: resolved weight   !
    ! nrules    (optional) number of rules that matched                !
    !------------------------------------------------------------------!

    type(StrucSettings), intent(inout) :: ss
    character(len=*),    intent(in)    :: path
    integer,             intent(inout) :: target
    double precision,    intent(inout) :: weight
    integer, optional,   intent(out)   :: nrules

    character(len=PATHLEN)              :: full, base
    integer, dimension(:), allocatable  :: matched
    integer                             :: nm, ie, iw, ib, i, j, tmp
    logical                             :: has_slash

    if (present(nrules)) nrules = 0
    if (.not. ss%init) return

    full = ss_normalize_path(path)
    i = index(full, '/', back=.true.)
    has_slash = (i > 0)
    base = full(i+1:)

    allocate(matched(ss%nEntries))
    nm = 0

    ! exact names (hash table)
    ib = string_hash(full, ss%nBuckets)
    ie = ss%head(ib)
    do while (ie > 0)
       if (ss%pattern(ie) == full) then
          if (ss%fullpath(ie) .or. (.not. has_slash)) then
             nm = nm + 1
             matched(nm) = ie
          end if
       end if
       ie = ss%next(ie)
    end do
    if (has_slash) then
       ib = string_hash(base, ss%nBuckets)
       ie = ss%head(ib)
       do while (ie > 0)
          if ((.not. ss%fullpath(ie)) .and. (ss%pattern(ie) == base)) then
             nm = nm + 1
             matched(nm) = ie
          end if
          ie = ss%next(ie)
       end do
    end if

    ! wildcard patterns
    do iw = 1, ss%nWild
       ie = ss%iwild(iw)
       if (ss%fullpath(ie)) then
          if (ss_glob_match(trim(ss%pattern(ie)), trim(full))) then
             nm = nm + 1
             matched(nm) = ie
          end if
       else
          if (ss_glob_match(trim(ss%pattern(ie)), trim(base))) then
             nm = nm + 1
             matched(nm) = ie
          end if
       end if
    end do

    ! apply in file order (insertion sort; nm is small)
    do i = 2, nm
       tmp = matched(i)
       j = i - 1
       do while (j >= 1)
          if (matched(j) <= tmp) exit
          matched(j+1) = matched(j)
          j = j - 1
       end do
       matched(j+1) = tmp
    end do
    do i = 1, nm
       ie = matched(i)
       ss%nmatch(ie) = ss%nmatch(ie) + 1
       if (ss%target(ie) /= TARGET_UNSET) target = ss%target(ie)
       if (ss%has_weight(ie)) weight = ss%weight(ie)
    end do

    if (present(nrules)) nrules = nm
    deallocate(matched)

  end subroutine ss_resolve

  !--------------------------------------------------------------------!
  !                      glob-style pattern match                      !
  !--------------------------------------------------------------------!

  function ss_glob_match(pattern, string) result(match)

    implicit none

    character(len=*), intent(in) :: pattern
    character(len=*), intent(in) :: string
    logical                      :: match

    integer :: ip, is, star_p, star_s, np, ns

    np = len(pattern)
    ns = len(string)
    ip = 1
    is = 1
    star_p = 0
    star_s = 0

    do while (is <= ns)
       if (ip <= np) then
          if (pattern(ip:ip) == '*') then
             star_p = ip
             star_s = is
             ip = ip + 1
             cycle
          else if ((pattern(ip:ip) == '?') .or. &
                   (pattern(ip:ip) == string(is:is))) then
             ip = ip + 1
             is = is + 1
             cycle
          end if
       end if
       if (star_p > 0) then
          ! backtrack: let the last '*' absorb one more character
          ip = star_p + 1
          star_s = star_s + 1
          is = star_s
       else
          match = .false.
          return
       end if
    end do

    do while (ip <= np)
       if (pattern(ip:ip) /= '*') exit
       ip = ip + 1
    end do

    match = (ip > np)

  end function ss_glob_match

  !--------------------------------------------------------------------!

  function ss_normalize_path(path) result(npath)

    implicit none

    character(len=*), intent(in) :: path
    character(len=PATHLEN)       :: npath

    npath = adjustl(path)
    do while (npath(1:2) == './')
       npath = npath(3:)
    end do

  end function ss_normalize_path

  !--------------------------------------------------------------------!

  function ss_target_name(target) result(name)

    implicit none

    integer, intent(in) :: target
    character(len=6)    :: name

    select case(target)
    case(TARGET_TOTAL)
       name = 'total'
    case(TARGET_ATOMIC)
       name = 'atomic'
    case default
       name = 'unset'
    end select

  end function ss_target_name

  !--------------------------------------------------------------------!

  function ss_target_id(name) result(target)

    implicit none

    character(len=*), intent(in) :: name
    integer                      :: target

    select case(trim(io_lower(adjustl(name))))
    case('total', 't', 'te', 'total_energy', 'energy')
       target = TARGET_TOTAL
    case('atomic', 'a', 'ae', 'atomic_energy', 'atomic_energies')
       target = TARGET_ATOMIC
    case default
       target = TARGET_UNSET
    end select

  end function ss_target_id

  !====================================================================!
  !                         private procedures                         !
  !====================================================================!

  subroutine parse_field(token, ss, ie, stat)

    implicit none

    character(len=*),    intent(in)    :: token
    type(StrucSettings), intent(inout) :: ss
    integer,             intent(in)    :: ie
    integer,             intent(out)   :: stat

    integer                :: i, t
    character(len=PATHLEN) :: key, val
    double precision       :: w

    stat = 0
    i = index(token, '=')
    if (i > 0) then
       key = io_lower(adjustl(token(1:i-1)))
       val = adjustl(token(i+1:))
       select case(trim(key))
       case('target', 'mode', 'energy')
          t = ss_target_id(val)
          if (t == TARGET_UNSET) then
             stat = 1
          else
             ss%target(ie) = t
          end if
       case('weight', 'w')
          read(val, *, iostat=stat) w
          if (stat == 0) then
             ss%weight(ie) = w
             ss%has_weight(ie) = .true.
          end if
       case default
          stat = 1
       end select
    else
       t = ss_target_id(token)
       if (t /= TARGET_UNSET) then
          ss%target(ie) = t
       else
          read(token, *, iostat=stat) w
          if (stat == 0) then
             ss%weight(ie) = w
             ss%has_weight(ie) = .true.
          end if
       end if
    end if
    if (stat /= 0) stat = 1

  end subroutine parse_field

  !--------------------------------------------------------------------!

  subroutine strip_comment(line)

    implicit none

    character(len=*), intent(inout) :: line

    integer :: i

    i = scan(line, '#!')
    if (i > 0) line(i:) = ' '
    ! tabs to spaces
    do i = 1, len_trim(line)
       if (iachar(line(i:i)) == 9) line(i:i) = ' '
    end do

  end subroutine strip_comment

  !--------------------------------------------------------------------!

  subroutine next_token(line, ipos, token)

    implicit none

    character(len=*), intent(in)    :: line
    integer,          intent(inout) :: ipos
    character(len=*), intent(out)   :: token

    integer :: i1, i2, n

    token = ' '
    n = len_trim(line)
    i1 = ipos
    do while (i1 <= n)
       if (line(i1:i1) /= ' ') exit
       i1 = i1 + 1
    end do
    if (i1 > n) then
       ipos = n + 1
       return
    end if
    i2 = i1
    do while (i2 <= n)
       if (line(i2:i2) == ' ') exit
       i2 = i2 + 1
    end do
    token = line(i1:i2-1)
    ipos = i2

  end subroutine next_token

  !--------------------------------------------------------------------!

  function string_hash(str, n) result(h)

    implicit none

    character(len=*), intent(in) :: str
    integer,          intent(in) :: n
    integer                      :: h

    integer, parameter :: i8 = selected_int_kind(18)
    integer(kind=i8)   :: hh
    integer            :: i

    hh = 5381_i8
    do i = 1, len_trim(str)
       hh = mod(hh*33_i8 + int(iachar(str(i:i)), i8), 2147483647_i8)
    end do
    h = int(mod(hh, int(n, i8)))

  end function string_hash

end module strucset
