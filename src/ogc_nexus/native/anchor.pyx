# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
"""이웃 블록이나 벽에 닿는 정수 좌표를 모아 네 가지 순서의 앞부분만 고른다.

``dense_bitset._select_candidates``와 같은 집합을 돌려준다. 충돌 판정은 하지 않는다.
"""

from libc.math cimport ceil, floor
from libc.stdlib cimport calloc, free
from libcpp.algorithm cimport sort
from libcpp.utility cimport pair
from libcpp.vector cimport vector

ctypedef long long key_t


cdef inline void _mark(
    unsigned char* marks,
    Py_ssize_t nx,
    Py_ssize_t ny,
    long x_lower,
    long y_lower,
    long x_value,
    long y_value,
) noexcept nogil:
    cdef Py_ssize_t dx
    cdef Py_ssize_t dy
    if (
        x_value < x_lower
        or y_value < y_lower
        or x_value >= x_lower + nx
        or y_value >= y_lower + ny
    ):
        return
    dx = <Py_ssize_t>(x_value - x_lower)
    dy = <Py_ssize_t>(y_value - y_lower)
    marks[dy * nx + dx] = 1


cdef inline void _mark_contacts(
    unsigned char* marks,
    Py_ssize_t nx,
    Py_ssize_t ny,
    long x_lower,
    long x_upper,
    long y_lower,
    long y_upper,
    double box_min_x,
    double box_max_x,
    double box_min_y,
    double box_max_y,
    double resident_left,
    double resident_bottom,
    double resident_right,
    double resident_top,
) noexcept nogil:
    cdef double x_target_0 = resident_left - box_max_x
    cdef double x_target_1 = resident_right - box_min_x
    cdef double y_target_0 = resident_bottom - box_max_y
    cdef double y_target_1 = resident_top - box_min_y
    cdef long xs[4]
    cdef long ys[4]
    cdef int xn = 0
    cdef int yn = 0
    cdef int i
    cdef int j
    cdef long value

    value = <long>floor(x_target_0)
    if x_lower <= value <= x_upper:
        xs[xn] = value
        xn += 1
    value = <long>ceil(x_target_0)
    if x_lower <= value <= x_upper and (xn == 0 or xs[xn - 1] != value):
        xs[xn] = value
        xn += 1
    value = <long>floor(x_target_1)
    if x_lower <= value <= x_upper:
        for i in range(xn):
            if xs[i] == value:
                break
        else:
            xs[xn] = value
            xn += 1
    value = <long>ceil(x_target_1)
    if x_lower <= value <= x_upper:
        for i in range(xn):
            if xs[i] == value:
                break
        else:
            xs[xn] = value
            xn += 1

    value = <long>floor(y_target_0)
    if y_lower <= value <= y_upper:
        ys[yn] = value
        yn += 1
    value = <long>ceil(y_target_0)
    if y_lower <= value <= y_upper and (yn == 0 or ys[yn - 1] != value):
        ys[yn] = value
        yn += 1
    value = <long>floor(y_target_1)
    if y_lower <= value <= y_upper:
        for i in range(yn):
            if ys[i] == value:
                break
        else:
            ys[yn] = value
            yn += 1
    value = <long>ceil(y_target_1)
    if y_lower <= value <= y_upper:
        for i in range(yn):
            if ys[i] == value:
                break
        else:
            ys[yn] = value
            yn += 1

    for i in range(xn):
        for j in range(yn):
            _mark(
                marks,
                nx,
                ny,
                x_lower,
                y_lower,
                xs[i],
                ys[j],
            )
        _mark(
            marks,
            nx,
            ny,
            x_lower,
            y_lower,
            xs[i],
            y_lower,
        )
        _mark(
            marks,
            nx,
            ny,
            x_lower,
            y_lower,
            xs[i],
            y_upper,
        )
    for j in range(yn):
        _mark(
            marks,
            nx,
            ny,
            x_lower,
            y_lower,
            x_lower,
            ys[j],
        )
        _mark(
            marks,
            nx,
            ny,
            x_lower,
            y_lower,
            x_upper,
            ys[j],
        )


def selected_contact_candidates(
    double box_min_x,
    double box_max_x,
    double box_min_y,
    double box_max_y,
    residents,
    domain,
    int probe_limit,
    candidate_breadth=None,
    Py_ssize_t max_cells=5_000_000,
):
    """고른 좌표를 (x, y) 목록으로 돌려준다."""

    cdef long x_lower
    cdef long x_upper
    cdef long y_lower
    cdef long y_upper
    cdef Py_ssize_t nx
    cdef Py_ssize_t ny
    cdef Py_ssize_t cells
    cdef Py_ssize_t index
    cdef Py_ssize_t dx
    cdef Py_ssize_t dy
    cdef Py_ssize_t quota
    cdef Py_ssize_t limit
    cdef Py_ssize_t key_index
    cdef long x_value
    cdef long y_value
    cdef key_t distance2
    cdef key_t composite
    cdef long center_x2
    cdef long center_y2
    cdef int breadth
    cdef object resident
    cdef object bounds
    cdef double resident_left
    cdef double resident_bottom
    cdef double resident_right
    cdef double resident_top
    cdef unsigned char* marks = NULL
    cdef unsigned char* selected = NULL
    cdef vector[pair[key_t, Py_ssize_t]] keys
    cdef list answer

    if probe_limit < 0:
        raise ValueError("probe_limit must be nonnegative")
    if candidate_breadth is None:
        breadth = probe_limit
    else:
        breadth = int(candidate_breadth)
        if breadth < 0:
            raise ValueError("candidate_breadth must be nonnegative")
        if breadth < probe_limit:
            breadth = probe_limit

    x_lower = int(domain[0])
    x_upper = int(domain[1])
    y_lower = int(domain[2])
    y_upper = int(domain[3])
    nx = <Py_ssize_t>(x_upper - x_lower + 1)
    ny = <Py_ssize_t>(y_upper - y_lower + 1)
    if nx <= 0 or ny <= 0:
        return ()
    if nx > max_cells // ny:
        raise MemoryError("anchor grid exceeds compiled max_cells")
    cells = nx * ny

    marks = <unsigned char*>calloc(cells, sizeof(unsigned char))
    selected = <unsigned char*>calloc(cells, sizeof(unsigned char))
    if marks == NULL or selected == NULL:
        if marks != NULL:
            free(marks)
        if selected != NULL:
            free(selected)
        raise MemoryError("unable to allocate anchor candidate grid")

    try:
        with nogil:
            _mark(
                marks,
                nx,
                ny,
                x_lower,
                y_lower,
                x_lower,
                y_lower,
            )
            _mark(
                marks,
                nx,
                ny,
                x_lower,
                y_lower,
                x_lower,
                y_upper,
            )
            _mark(
                marks,
                nx,
                ny,
                x_lower,
                y_lower,
                x_upper,
                y_lower,
            )
            _mark(
                marks,
                nx,
                ny,
                x_lower,
                y_lower,
                x_upper,
                y_upper,
            )

        for resident in residents:
            bounds = resident.bounds
            resident_left = float(bounds.left)
            resident_bottom = float(bounds.bottom)
            resident_right = float(bounds.right)
            resident_top = float(bounds.top)
            with nogil:
                _mark_contacts(
                    marks,
                    nx,
                    ny,
                    x_lower,
                    x_upper,
                    y_lower,
                    y_upper,
                    box_min_x,
                    box_max_x,
                    box_min_y,
                    box_max_y,
                    resident_left,
                    resident_bottom,
                    resident_right,
                    resident_top,
                )

        quota = 4 * breadth
        if quota < 8:
            quota = 8
        keys.reserve(cells)

        # (y, x)
        for index in range(cells):
            if marks[index] == 0:
                continue
            dy = index // nx
            dx = index - dy * nx
            composite = <key_t>dy * nx + dx
            keys.push_back(pair[key_t, Py_ssize_t](composite, index))
        sort(keys.begin(), keys.end())
        limit = quota if quota < <Py_ssize_t>keys.size() else <Py_ssize_t>keys.size()
        for key_index in range(limit):
            selected[keys[key_index].second] = 1

        # (x, y)
        keys.clear()
        for index in range(cells):
            if marks[index] == 0:
                continue
            dy = index // nx
            dx = index - dy * nx
            composite = <key_t>dx * ny + dy
            keys.push_back(pair[key_t, Py_ssize_t](composite, index))
        sort(keys.begin(), keys.end())
        limit = quota if quota < <Py_ssize_t>keys.size() else <Py_ssize_t>keys.size()
        for key_index in range(limit):
            selected[keys[key_index].second] = 1

        # (x + y, y, x)
        keys.clear()
        for index in range(cells):
            if marks[index] == 0:
                continue
            dy = index // nx
            dx = index - dy * nx
            composite = (
                (<key_t>(dx + dy) * ny + dy) * nx + dx
            )
            keys.push_back(pair[key_t, Py_ssize_t](composite, index))
        sort(keys.begin(), keys.end())
        limit = quota if quota < <Py_ssize_t>keys.size() else <Py_ssize_t>keys.size()
        for key_index in range(limit):
            selected[keys[key_index].second] = 1

        # (중심까지의 Manhattan 거리, y, x). 거리를 두 배로 해 정수로 다룬다.
        center_x2 = x_lower + x_upper
        center_y2 = y_lower + y_upper
        keys.clear()
        for index in range(cells):
            if marks[index] == 0:
                continue
            dy = index // nx
            dx = index - dy * nx
            x_value = x_lower + dx
            y_value = y_lower + dy
            distance2 = abs(2 * x_value - center_x2) + abs(
                2 * y_value - center_y2
            )
            composite = (
                (distance2 * ny + dy) * nx + dx
            )
            keys.push_back(pair[key_t, Py_ssize_t](composite, index))
        sort(keys.begin(), keys.end())
        limit = quota if quota < <Py_ssize_t>keys.size() else <Py_ssize_t>keys.size()
        for key_index in range(limit):
            selected[keys[key_index].second] = 1

        answer = []
        for index in range(cells):
            if selected[index] == 0:
                continue
            dy = index // nx
            dx = index - dy * nx
            answer.append((x_lower + dx, y_lower + dy))
        return tuple(answer)
    finally:
        free(marks)
        free(selected)
