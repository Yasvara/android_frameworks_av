/*
 * Copyright (C) 2007 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#define LOG_TAG "AudioResamplerCubic"

#include <stdint.h>
#include <string.h>
#include <sys/types.h>

#include <log/log.h>

#include "AudioResamplerCubic.h"
#include "audioprocessing_rs.h"

namespace android {
// ----------------------------------------------------------------------------

void AudioResamplerCubic::init() {
    memset(&left, 0, sizeof(state));
    memset(&right, 0, sizeof(state));
}

size_t AudioResamplerCubic::resample(int32_t* out, size_t outFrameCount,
        AudioBufferProvider* provider) {

    // should never happen, but we overflow if it does
    // ALOG_ASSERT(outFrameCount < 32767);

    // select the appropriate resampler
    switch (mChannelCount) {
    case 1:
        return resampleMono16(out, outFrameCount, provider);
    case 2:
        return resampleStereo16(out, outFrameCount, provider);
    default:
        LOG_ALWAYS_FATAL("invalid channel count: %d", mChannelCount);
        return 0;
    }
}

size_t AudioResamplerCubic::resampleStereo16(int32_t* out, size_t outFrameCount,
        AudioBufferProvider* provider) {

    int32_t vl = mVolume[0];
    int32_t vr = mVolume[1];

    size_t inputIndex = mInputIndex;
    uint32_t phaseFraction = mPhaseFraction;
    uint32_t phaseIncrement = mPhaseIncrement;
    size_t outputIndex = 0;
    size_t outputSampleCount = outFrameCount * 2;
    size_t inFrameCount = getInFrameCountRequired(outFrameCount);

    static_assert(sizeof(state) == sizeof(ApCubicChannelState),
                  "AudioResamplerCubic::state layout mismatch");

    while (outputIndex < outputSampleCount) {
        if (mBuffer.frameCount == 0) {
            mBuffer.frameCount = inFrameCount;
            provider->getNextBuffer(&mBuffer);
            if (mBuffer.raw == NULL) {
                break;
            }
            inputIndex = 0;
        }
        const size_t availIn = (inputIndex < mBuffer.frameCount) ? (mBuffer.frameCount - inputIndex) : 0;
        const size_t remOutFrames = (outputSampleCount - outputIndex) / 2;
        size_t consumedIn = 0;
        const size_t written = ap_rs_cubic_resample_stereo16(
                reinterpret_cast<ApCubicChannelState*>(&left),
                reinterpret_cast<ApCubicChannelState*>(&right),
                &out[outputIndex], remOutFrames,
                mBuffer.i16 + inputIndex * 2, availIn,
                &phaseFraction, phaseIncrement, vl, vr, &consumedIn);
        outputIndex += written * 2;
        inputIndex += consumedIn;
        if (inputIndex >= mBuffer.frameCount) {
            inputIndex = 0;
            provider->releaseBuffer(&mBuffer);
        }
        if (written == 0 && consumedIn == 0) {
            break;
        }
    }
    // ALOGW("Done: index=%d, fraction=%u", inputIndex, phaseFraction);
    mInputIndex = inputIndex;
    mPhaseFraction = phaseFraction;
    return outputIndex / 2 /* channels for stereo */;
}

size_t AudioResamplerCubic::resampleMono16(int32_t* out, size_t outFrameCount,
        AudioBufferProvider* provider) {

    int32_t vl = mVolume[0];
    int32_t vr = mVolume[1];

    size_t inputIndex = mInputIndex;
    uint32_t phaseFraction = mPhaseFraction;
    uint32_t phaseIncrement = mPhaseIncrement;
    size_t outputIndex = 0;
    size_t outputSampleCount = outFrameCount * 2;
    size_t inFrameCount = getInFrameCountRequired(outFrameCount);

    static_assert(sizeof(state) == sizeof(ApCubicChannelState),
                  "AudioResamplerCubic::state layout mismatch");

    while (outputIndex < outputSampleCount) {
        if (mBuffer.frameCount == 0) {
            mBuffer.frameCount = inFrameCount;
            provider->getNextBuffer(&mBuffer);
            if (mBuffer.raw == NULL) {
                break;
            }
            inputIndex = 0;
        }
        const size_t availIn = (inputIndex < mBuffer.frameCount) ? (mBuffer.frameCount - inputIndex) : 0;
        const size_t remOutFrames = (outputSampleCount - outputIndex) / 2;
        size_t consumedIn = 0;
        const size_t written = ap_rs_cubic_resample_mono16(
                reinterpret_cast<ApCubicChannelState*>(&left),
                &out[outputIndex], remOutFrames,
                mBuffer.i16 + inputIndex, availIn,
                &phaseFraction, phaseIncrement, vl, vr, &consumedIn);
        outputIndex += written * 2;
        inputIndex += consumedIn;
        if (inputIndex >= mBuffer.frameCount) {
            inputIndex = 0;
            provider->releaseBuffer(&mBuffer);
        }
        if (written == 0 && consumedIn == 0) {
            break;
        }
    }
    // ALOGW("Done: index=%d, fraction=%u", inputIndex, phaseFraction);
    mInputIndex = inputIndex;
    mPhaseFraction = phaseFraction;
    return outputIndex;
}

// ----------------------------------------------------------------------------
} // namespace android
