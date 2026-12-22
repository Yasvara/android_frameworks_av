/*
**
** Copyright 2015, The Android Open Source Project
**
** Licensed under the Apache License, Version 2.0 (the "License");
** you may not use this file except in compliance with the License.
** You may obtain a copy of the License at
**
**     http://www.apache.org/licenses/LICENSE-2.0
**
** Unless required by applicable law or agreed to in writing, software
** distributed under the License is distributed on an "AS IS" BASIS,
** WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
** See the License for the specific language governing permissions and
** limitations under the License.
*/

#define LOG_TAG "ServiceLog"
#include <utils/Log.h>

#include <string.h>

#include "ServiceLog.h"
#include "mediaresourcemanager_rs.h"

static const size_t kDefaultMaxNum = 100;

namespace android {

ServiceLog::ServiceLog() : mRsLog(mrm_rs_service_log_new(kDefaultMaxNum)) {}

ServiceLog::ServiceLog(size_t maxNum) : mRsLog(mrm_rs_service_log_new(maxNum)) {}

ServiceLog::~ServiceLog() {
    mrm_rs_service_log_free(mRsLog);
    mRsLog = nullptr;
}

void ServiceLog::add(const String8 &log) {
    mrm_rs_service_log_add(
            mRsLog,
            reinterpret_cast<const uint8_t*>(log.c_str()),
            log.size());
}

String8 ServiceLog::toString(const char *linePrefix) const {
    uint8_t* out_ptr = nullptr;
    size_t out_len = 0;
    const size_t prefix_len = linePrefix ? strlen(linePrefix) : 0;
    mrm_rs_service_log_to_string(
            mRsLog,
            reinterpret_cast<const uint8_t*>(linePrefix),
            prefix_len,
            &out_ptr,
            &out_len);
    String8 result;
    if (out_ptr != nullptr) {
        if (out_len > 0) {
            result.setTo(reinterpret_cast<const char*>(out_ptr), out_len);
        }
        mrm_rs_string_free(out_ptr, out_len);
    }
    return result;
}

} // namespace android
