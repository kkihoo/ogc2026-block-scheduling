# cython: language_level=3
"""후보 좌표마다 외접 사각형이 겹치는 넓이를 구해 정렬 키를 만든다."""

from libc.stdlib cimport calloc, free


def rank_contact_candidates(
    double box_min_x,
    double box_max_x,
    double box_min_y,
    double box_max_y,
    candidates,
    residents,
    int policy_code,
    double epsilon=1e-9,
):
    cdef Py_ssize_t resident_count = len(residents)
    cdef Py_ssize_t resident_index
    cdef object resident
    cdef object bounds
    cdef object candidate
    cdef long x_value
    cdef long y_value
    cdef double left
    cdef double right
    cdef double bottom
    cdef double top
    cdef double overlap_right
    cdef double overlap_left
    cdef double overlap_top
    cdef double overlap_bottom
    cdef double overlap_width
    cdef double overlap_height
    cdef double overlap_area
    cdef double total_overlap
    cdef double maximum_overlap
    cdef double* resident_bounds = NULL
    cdef list overlap_indices
    cdef list answer = []
    cdef object rank_key

    if policy_code < 0 or policy_code > 2:
        raise ValueError("policy_code must be 0, 1, or 2")
    if resident_count:
        resident_bounds = <double*>calloc(
            resident_count * 4,
            sizeof(double),
        )
        if resident_bounds == NULL:
            raise MemoryError("unable to allocate resident bounds")
    try:
        for resident_index in range(resident_count):
            resident = residents[resident_index]
            bounds = resident.bounds
            resident_bounds[resident_index * 4] = float(bounds.left)
            resident_bounds[resident_index * 4 + 1] = float(bounds.bottom)
            resident_bounds[resident_index * 4 + 2] = float(bounds.right)
            resident_bounds[resident_index * 4 + 3] = float(bounds.top)

        for candidate in candidates:
            x_value = int(candidate[0])
            y_value = int(candidate[1])
            left = x_value + box_min_x
            right = x_value + box_max_x
            bottom = y_value + box_min_y
            top = y_value + box_max_y
            total_overlap = 0.0
            maximum_overlap = 0.0
            overlap_indices = []
            for resident_index in range(resident_count):
                overlap_right = (
                    right
                    if right < resident_bounds[resident_index * 4 + 2]
                    else resident_bounds[resident_index * 4 + 2]
                )
                overlap_left = (
                    left
                    if left > resident_bounds[resident_index * 4]
                    else resident_bounds[resident_index * 4]
                )
                overlap_width = overlap_right - overlap_left
                if overlap_width <= 0.0:
                    continue
                overlap_top = (
                    top
                    if top < resident_bounds[resident_index * 4 + 3]
                    else resident_bounds[resident_index * 4 + 3]
                )
                overlap_bottom = (
                    bottom
                    if bottom > resident_bounds[resident_index * 4 + 1]
                    else resident_bounds[resident_index * 4 + 1]
                )
                overlap_height = overlap_top - overlap_bottom
                if overlap_height <= 0.0:
                    continue
                overlap_area = overlap_width * overlap_height
                if overlap_area <= epsilon:
                    continue
                overlap_indices.append(resident_index)
                total_overlap += overlap_area
                if overlap_area > maximum_overlap:
                    maximum_overlap = overlap_area
            if not overlap_indices:
                continue
            if policy_code == 0:
                rank_key = (
                    top, right, -total_overlap, -maximum_overlap,
                    y_value, x_value,
                )
            elif policy_code == 1:
                rank_key = (
                    -total_overlap, -maximum_overlap, top, right,
                    y_value, x_value,
                )
            else:
                rank_key = (
                    total_overlap, maximum_overlap, top, right,
                    y_value, x_value,
                )
            answer.append(
                (rank_key, x_value, y_value, tuple(overlap_indices))
            )
        return answer
    finally:
        if resident_bounds != NULL:
            free(resident_bounds)
