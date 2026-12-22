#define LOG_TAG "main_extractorservice"

#include "mediaextractor_bridge.h"

#include <signal.h>
#include <stdint.h>

#include <binder/IPCThreadState.h>
#include <binder/IServiceManager.h>
#include <binder/ProcessState.h>
#include <mediautils/LimitProcessMemory.h>
#include <utils/Log.h>
#include <utils/misc.h>

#include "MediaExtractorService.h"
#include "minijail.h"

using namespace android;

static const char kSystemSeccompPolicyPath[] =
        "/apex/com.android.media/etc/seccomp_policy/mediaextractor.policy";
static const char kVendorSeccompPolicyPath[] =
        "/vendor/etc/seccomp_policy/mediaextractor.policy";

extern "C" {

void mediaextractor_bridge_pre_minijail(void) {
#if __has_feature(hwaddress_sanitizer)
    ALOGI("disable media.extractor memory limits (hwasan enabled)");
#else
    ALOGI("enable media.extractor memory limits (yasvara-rust)");
    limitProcessMemory(
            "ro.media.maxmem",
            SIZE_MAX,
            20);
#endif

    signal(SIGPIPE, SIG_IGN);

    // b/62255959: force libutils.so to dlopen vendor libutils.so before minijail activates.
    android::report_sysprop_change();
}

void mediaextractor_bridge_enter_minijail(void) {
    SetUpMinijail(kSystemSeccompPolicyPath, kVendorSeccompPolicyPath);
}

void mediaextractor_bridge_run_service(void) {
    sp<ProcessState> proc(ProcessState::self());
    sp<IServiceManager> sm = defaultServiceManager();
    (void)sm;
    MediaExtractorService::instantiate();

    ProcessState::self()->startThreadPool();
    IPCThreadState::self()->joinThreadPool();
}

}  // extern "C"
