#pragma once

#ifdef __cplusplus
extern "C" {
#endif

void mediaextractor_bridge_pre_minijail(void);
void mediaextractor_bridge_enter_minijail(void);
void mediaextractor_bridge_run_service(void);

#ifdef __cplusplus
}
#endif
