# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
"""삼각형 쌍을 잘라 겹친 넓이를 더한다."""

from libc.math cimport fabs


cdef inline double _cross(
    double ax,
    double ay,
    double bx,
    double by,
    double px,
    double py,
) noexcept nogil:
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


cdef double _triangle_intersection_area(
    double ax0,
    double ay0,
    double ax1,
    double ay1,
    double ax2,
    double ay2,
    double bx0,
    double by0,
    double bx1,
    double by1,
    double bx2,
    double by2,
) noexcept nogil:
    cdef double sx[8]
    cdef double sy[8]
    cdef double tx[8]
    cdef double ty[8]
    cdef double clip_x0[3]
    cdef double clip_y0[3]
    cdef double clip_x1[3]
    cdef double clip_y1[3]
    cdef double orientation
    cdef double sign
    cdef double d_start
    cdef double d_end
    cdef double denominator
    cdef double ratio
    cdef double area
    cdef int count = 3
    cdef int next_count
    cdef int edge
    cdef int index
    cdef int previous

    sx[0] = ax0
    sy[0] = ay0
    sx[1] = ax1
    sy[1] = ay1
    sx[2] = ax2
    sy[2] = ay2

    clip_x0[0] = bx0
    clip_y0[0] = by0
    clip_x1[0] = bx1
    clip_y1[0] = by1
    clip_x0[1] = bx1
    clip_y0[1] = by1
    clip_x1[1] = bx2
    clip_y1[1] = by2
    clip_x0[2] = bx2
    clip_y0[2] = by2
    clip_x1[2] = bx0
    clip_y1[2] = by0

    orientation = _cross(bx0, by0, bx1, by1, bx2, by2)
    if orientation == 0.0:
        return 0.0
    sign = 1.0 if orientation > 0.0 else -1.0

    for edge in range(3):
        if count == 0:
            return 0.0
        next_count = 0
        previous = count - 1
        d_start = sign * _cross(
            clip_x0[edge],
            clip_y0[edge],
            clip_x1[edge],
            clip_y1[edge],
            sx[previous],
            sy[previous],
        )
        for index in range(count):
            d_end = sign * _cross(
                clip_x0[edge],
                clip_y0[edge],
                clip_x1[edge],
                clip_y1[edge],
                sx[index],
                sy[index],
            )
            if d_end >= 0.0:
                if d_start < 0.0:
                    denominator = d_start - d_end
                    if denominator != 0.0:
                        ratio = d_start / denominator
                        tx[next_count] = (
                            sx[previous]
                            + ratio * (sx[index] - sx[previous])
                        )
                        ty[next_count] = (
                            sy[previous]
                            + ratio * (sy[index] - sy[previous])
                        )
                        next_count += 1
                tx[next_count] = sx[index]
                ty[next_count] = sy[index]
                next_count += 1
            elif d_start >= 0.0:
                denominator = d_start - d_end
                if denominator != 0.0:
                    ratio = d_start / denominator
                    tx[next_count] = (
                        sx[previous]
                        + ratio * (sx[index] - sx[previous])
                    )
                    ty[next_count] = (
                        sy[previous]
                        + ratio * (sy[index] - sy[previous])
                    )
                    next_count += 1
            previous = index
            d_start = d_end

        count = next_count
        for index in range(count):
            sx[index] = tx[index]
            sy[index] = ty[index]

    if count < 3:
        return 0.0
    area = 0.0
    previous = count - 1
    for index in range(count):
        area += sx[previous] * sy[index] - sx[index] * sy[previous]
        previous = index
    return 0.5 * fabs(area)


def intersection_area_until(
    double[:, ::1] left,
    double[:, ::1] right,
    double left_offset_x,
    double left_offset_y,
    double right_offset_x,
    double right_offset_y,
    double stop_after,
):
    """겹친 넓이의 합이 ``stop_after``를 넘는 순간 멈춘다."""

    cdef Py_ssize_t left_index
    cdef Py_ssize_t right_index
    cdef double left_min_x
    cdef double left_min_y
    cdef double left_max_x
    cdef double left_max_y
    cdef double right_min_x
    cdef double right_min_y
    cdef double right_max_x
    cdef double right_max_y
    cdef double total = 0.0
    for left_index in range(left.shape[0]):
        left_min_x = left[left_index, 6] + left_offset_x
        left_min_y = left[left_index, 7] + left_offset_y
        left_max_x = left[left_index, 8] + left_offset_x
        left_max_y = left[left_index, 9] + left_offset_y
        for right_index in range(right.shape[0]):
            right_min_x = right[right_index, 6] + right_offset_x
            right_min_y = right[right_index, 7] + right_offset_y
            right_max_x = right[right_index, 8] + right_offset_x
            right_max_y = right[right_index, 9] + right_offset_y
            if (
                left_max_x <= right_min_x
                or right_max_x <= left_min_x
                or left_max_y <= right_min_y
                or right_max_y <= left_min_y
            ):
                continue
            total += _triangle_intersection_area(
                left[left_index, 0] + left_offset_x,
                left[left_index, 1] + left_offset_y,
                left[left_index, 2] + left_offset_x,
                left[left_index, 3] + left_offset_y,
                left[left_index, 4] + left_offset_x,
                left[left_index, 5] + left_offset_y,
                right[right_index, 0] + right_offset_x,
                right[right_index, 1] + right_offset_y,
                right[right_index, 2] + right_offset_x,
                right[right_index, 3] + right_offset_y,
                right[right_index, 4] + right_offset_x,
                right[right_index, 5] + right_offset_y,
            )
            if total > stop_after:
                return total
    return total
