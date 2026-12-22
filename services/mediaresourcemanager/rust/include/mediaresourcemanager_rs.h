#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MrmServiceLog MrmServiceLog;

MrmServiceLog* mrm_rs_service_log_new(size_t max_num);
void mrm_rs_service_log_free(MrmServiceLog* ptr);
void mrm_rs_service_log_add(MrmServiceLog* ptr, const uint8_t* msg_ptr, size_t msg_len);
void mrm_rs_service_log_to_string(
        const MrmServiceLog* ptr, const uint8_t* prefix_ptr, size_t prefix_len,
        uint8_t** out_ptr, size_t* out_len);
void mrm_rs_string_free(uint8_t* ptr, size_t len);

bool mrm_rs_contains_client_id(const int64_t* ids_ptr, size_t len, int64_t target_id);

bool mrm_rs_find_lowest_priority_idx(
        const int32_t* priorities_ptr, const uint8_t* eligible_ptr, size_t len,
        size_t* out_idx, int32_t* out_prio);

bool mrm_rs_find_biggest_client_idx(
        const uint64_t* values_ptr, const uint8_t* eligible_ptr, size_t len,
        size_t* out_idx, uint64_t* out_val);

bool mrm_rs_find_least_important_biggest_idx(
        const uint64_t* values_ptr, const int32_t* importances_ptr, size_t len,
        int32_t calling_importance, size_t* out_idx);

uint64_t mrm_rs_sum_u64(const uint64_t* values_ptr, size_t len);

#ifdef __cplusplus
}
#endif
