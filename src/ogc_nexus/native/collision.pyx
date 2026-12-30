# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
"""변이 교차하는지, 한쪽이 다른 쪽 안에 있는지로 다각형 충돌을 가린다."""

cdef double EPS = 1e-9


cdef inline bint _on_segment(
    double px,
    double py,
    double ax,
    double ay,
    double bx,
    double by,
) noexcept nogil:
    cdef double low_x = ax if ax < bx else bx
    cdef double high_x = ax if ax > bx else bx
    cdef double low_y = ay if ay < by else by
    cdef double high_y = ay if ay > by else by
    return (
        low_x - EPS <= px <= high_x + EPS
        and low_y - EPS <= py <= high_y + EPS
    )


cdef inline int _segment_cross(
    double ax,
    double ay,
    double rx,
    double ry,
    double cx,
    double cy,
    double sx,
    double sy,
) noexcept nogil:
    cdef double d1 = sx * (ay - cy) - sy * (ax - cx)
    cdef double d2 = sx * (ay + ry - cy) - sy * (ax + rx - cx)
    cdef double d3 = rx * (cy - ay) - ry * (cx - ax)
    cdef double d4 = rx * (cy + sy - ay) - ry * (cx + sx - ax)
    if (
        ((d1 > EPS and d2 < -EPS) or (d1 < -EPS and d2 > EPS))
        and ((d3 > EPS and d4 < -EPS) or (d3 < -EPS and d4 > EPS))
    ):
        return 2
    if abs(d1) <= EPS and _on_segment(
        ax,
        ay,
        cx,
        cy,
        cx + sx,
        cy + sy,
    ):
        return 1
    if abs(d2) <= EPS and _on_segment(
        ax + rx,
        ay + ry,
        cx,
        cy,
        cx + sx,
        cy + sy,
    ):
        return 1
    if abs(d3) <= EPS and _on_segment(
        cx,
        cy,
        ax,
        ay,
        ax + rx,
        ay + ry,
    ):
        return 1
    if abs(d4) <= EPS and _on_segment(
        cx + sx,
        cy + sy,
        ax,
        ay,
        ax + rx,
        ay + ry,
    ):
        return 1
    return 0


cdef inline bint _strict_inside(
    double px,
    double py,
    double[:, ::1] edges,
    double offset_x,
    double offset_y,
) noexcept nogil:
    cdef bint inside = False
    cdef Py_ssize_t index
    cdef Py_ssize_t count = edges.shape[0]
    cdef double ax
    cdef double ay
    cdef double ex
    cdef double ey
    cdef double by
    for index in range(count):
        ax = edges[index, 0] + offset_x
        ay = edges[index, 1] + offset_y
        ex = edges[index, 2]
        ey = edges[index, 3]
        by = ay + ey
        if (ay > py) != (by > py):
            if px < ax + ex * (py - ay) / ey - EPS:
                inside = not inside
    return inside


cdef int _poly_core(
    double[:, ::1] left,
    double[:, ::1] right,
    double left_interior_x,
    double left_interior_y,
    double right_interior_x,
    double right_interior_y,
    double left_offset_x,
    double left_offset_y,
    double right_offset_x,
    double right_offset_y,
) noexcept nogil:
    cdef Py_ssize_t left_count = left.shape[0]
    cdef Py_ssize_t right_count = right.shape[0]
    cdef Py_ssize_t left_index
    cdef Py_ssize_t right_index
    cdef int crossed
    cdef bint near = False
    cdef double ax
    cdef double ay
    cdef double cx
    cdef double cy
    for left_index in range(left_count):
        ax = left[left_index, 0] + left_offset_x
        ay = left[left_index, 1] + left_offset_y
        for right_index in range(right_count):
            cx = right[right_index, 0] + right_offset_x
            cy = right[right_index, 1] + right_offset_y
            crossed = _segment_cross(
                ax,
                ay,
                left[left_index, 2],
                left[left_index, 3],
                cx,
                cy,
                right[right_index, 2],
                right[right_index, 3],
            )
            if crossed == 2:
                return 1
            if crossed == 1:
                near = True

    for left_index in range(left_count):
        if _strict_inside(
            left[left_index, 0] + left_offset_x,
            left[left_index, 1] + left_offset_y,
            right,
            right_offset_x,
            right_offset_y,
        ):
            return 1
    for right_index in range(right_count):
        if _strict_inside(
            right[right_index, 0] + right_offset_x,
            right[right_index, 1] + right_offset_y,
            left,
            left_offset_x,
            left_offset_y,
        ):
            return 1
    if _strict_inside(
        left_interior_x + left_offset_x,
        left_interior_y + left_offset_y,
        right,
        right_offset_x,
        right_offset_y,
    ):
        return 1
    if _strict_inside(
        right_interior_x + right_offset_x,
        right_interior_y + right_offset_y,
        left,
        left_offset_x,
        left_offset_y,
    ):
        return 1
    if near:
        return 2
    return 0


def poly_overlap_offset_core(
    double[:, ::1] left,
    double[:, ::1] right,
    double left_interior_x,
    double left_interior_y,
    double right_interior_x,
    double right_interior_y,
    double left_offset_x,
    double left_offset_y,
    double right_offset_x=0.0,
    double right_offset_y=0.0,
):
    """0은 떨어져 있음, 1은 겹침, 2는 경계가 닿아 판단 보류."""

    cdef int result
    with nogil:
        result = _poly_core(
            left,
            right,
            left_interior_x,
            left_interior_y,
            right_interior_x,
            right_interior_y,
            left_offset_x,
            left_offset_y,
            right_offset_x,
            right_offset_y,
        )
    return result
