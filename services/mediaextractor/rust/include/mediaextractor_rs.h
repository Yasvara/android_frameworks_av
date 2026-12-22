#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

uint32_t mediaextractor_rs_classify_header(const uint8_t* buf_ptr, size_t len);
bool mediaextractor_rs_uuid_eq(const uint8_t* a_ptr, const uint8_t* b_ptr);
void mediaextractor_rs_record_make_extractor(uint32_t hint, bool ok);
void mediaextractor_rs_record_make_datasource(void);
void mediaextractor_rs_record_get_supported_types(void);
size_t mediaextractor_rs_format_stats(uint8_t* out_ptr, size_t max_len);

#ifdef __cplusplus
}
#endif
