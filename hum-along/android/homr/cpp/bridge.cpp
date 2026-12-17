// The page reader's JNI face, as Reader/PageReaderBridge.mm is its Objective-C one: BGR pixels in,
// straightened staffs with their grids and noteheads out. Segnet runs in Kotlin (ca.fatline.humalong.homr.Segnet).
#include <jni.h>
#include <opencv2/core.hpp>
#include "homr/reader.hpp"

namespace {

/// A Java exception is waiting (segnet failed, or the reading was cancelled): leave read_page.
struct JavaThrew {};

const size_t PIXELS = size_t(320) * 320, TILE = 3 * PIXELS, CLASSES = 6;

/// The 16-bit float of a pixel, 0 to 255: exact.
uint16_t half(int v) {
    if (v == 0) return 0;
    int e = 31 - __builtin_clz(unsigned(v));
    return uint16_t((e + 15) << 10 | (v << (10 - e) & 0x3ff));
}

/// A whole number in the order of the 16-bit floats, -0 and 0 alike.
inline int16_t order(uint16_t h) {
    int16_t size = int16_t(h & 0x7fff);
    return h & 0x8000 ? int16_t(-size) : size;
}

/// Runs segnet a tile at a time, from its `tile` to its `scores` (16-bit floats, planes); the likeliest class of a pixel
/// wins, the first of them in a tie.
homr::SegnetRunner kotlin_runner(JNIEnv* env, jobject segnet, jobject tile, jobject scores) {
    jmethodID run = env->GetMethodID(env->GetObjectClass(segnet), "run", "()V");
    if (!run) throw JavaThrew();
    auto in = static_cast<uint16_t*>(env->GetDirectBufferAddress(tile));
    auto out = static_cast<const uint16_t*>(env->GetDirectBufferAddress(scores));
    if (env->GetDirectBufferCapacity(tile) != jlong(2 * TILE) || env->GetDirectBufferCapacity(scores) != jlong(2 * CLASSES * PIXELS))
        throw std::runtime_error("segnet's buffers don't match its tiles");
    std::vector<uint16_t> halves(256);
    for (int v = 0; v < 256; v++) halves[size_t(v)] = half(v);
    return [=](const std::vector<std::vector<float>>& batch) {
        std::vector<std::vector<uint8_t>> all;
        for (auto& pixels : batch) {
            for (size_t i = 0; i < TILE; i++) in[i] = halves[uint8_t(pixels[i])];
            env->CallVoidMethod(segnet, run);
            if (env->ExceptionCheck()) throw JavaThrew();
            std::vector<uint8_t> classes(PIXELS, 0);
            std::vector<int16_t> best(PIXELS);
            for (size_t p = 0; p < PIXELS; p++) best[p] = order(out[p]);
            for (size_t c = 1; c < CLASSES; c++)
                for (size_t p = 0; p < PIXELS; p++) {
                    int16_t s = order(out[c * PIXELS + p]);
                    classes[p] = s > best[p] ? uint8_t(c) : classes[p];
                    best[p] = std::max(s, best[p]);
                }
            all.push_back(std::move(classes));
        }
        return all;
    };
}

jbyteArray bytes(JNIEnv* env, const uint8_t* data, size_t n) {
    jbyteArray a = env->NewByteArray(jsize(n));
    if (!a) throw JavaThrew();
    env->SetByteArrayRegion(a, 0, jsize(n), reinterpret_cast<const jbyte*>(data));
    return a;
}

jdoubleArray doubles(JNIEnv* env, const std::vector<double>& v) {
    jdoubleArray a = env->NewDoubleArray(jsize(v.size()));
    if (!a) throw JavaThrew();
    env->SetDoubleArrayRegion(a, 0, jsize(v.size()), v.data());
    return a;
}

}  // namespace

/// NativePageReader.read: calls out.staff(...) for each staff, top to bottom; returns the log.
extern "C" JNIEXPORT jstring JNICALL Java_ca_fatline_humalong_homr_NativePageReader_read(
    JNIEnv* env, jobject, jbyteArray bgr, jint width, jint height, jobject segnet, jobject tile,
    jobject scores, jobject out) {
    try {
        cv::Mat image(height, width, CV_8UC3);
        if (env->GetArrayLength(bgr) != jsize(image.total() * 3)) throw std::runtime_error("pixels don't match the size");
        env->GetByteArrayRegion(bgr, 0, jsize(image.total() * 3), reinterpret_cast<jbyte*>(image.data));
        homr::SegnetRunner runner = kotlin_runner(env, segnet, tile, scores);
        homr::PageResult res;
        try {
            res = homr::read_page(image, runner);
        } catch (const std::runtime_error& e) {  // its own word for a picture it finds no staffs on; OpenCV's and memory's are others
            env->ThrowNew(env->FindClass("java/util/NoSuchElementException"), e.what());
            return nullptr;
        }

        jmethodID add = env->GetMethodID(env->GetObjectClass(out), "staff", "([BIIIZ[D[D[B)V");
        if (!add) throw JavaThrew();
        for (auto& s : res.staffs) {
            cv::Mat img = s.image.isContinuous() ? s.image : s.image.clone();
            std::vector<double> grid, heads;  // x, y a point; x, y, unit, lower, position, stem, flags, dotted a head
            std::vector<uint8_t> crops;       // 32 × 32 a head
            for (auto& row : s.grid)
                for (auto& p : row) grid.insert(grid.end(), {p.x, p.y});
            for (auto& h : s.noteheads) {
                heads.insert(heads.end(), {h.page.x, h.page.y, h.unit, h.lower ? 1.0 : 0.0, double(h.position),
                                             double(h.stem), double(h.flags), h.dotted ? 1.0 : 0.0});
                crops.insert(crops.end(), h.crop.begin(), h.crop.end());
            }
            jbyteArray pixels = bytes(env, img.data, img.total()), c = bytes(env, crops.data(), crops.size());
            jdoubleArray g = doubles(env, grid), n = doubles(env, heads);
            env->CallVoidMethod(out, add, pixels, jint(s.system), jint(s.index), jint(s.staff_in_system),
                                jboolean(s.is_grandstaff), g, n, c);
            if (env->ExceptionCheck()) throw JavaThrew();
            for (jobject o : {jobject(pixels), jobject(c), jobject(g), jobject(n)}) env->DeleteLocalRef(o);
        }
        return env->NewStringUTF(res.log.c_str());
    } catch (const JavaThrew&) {
        return nullptr;  // the Java exception goes on to the caller
    } catch (const std::exception& e) {
        auto cv = dynamic_cast<const cv::Exception*>(&e);
        bool memory = dynamic_cast<const std::bad_alloc*>(&e) || (cv && cv->code == cv::Error::StsNoMem);
        env->ThrowNew(env->FindClass(memory ? "java/lang/OutOfMemoryError" : "java/lang/RuntimeException"), e.what());
        return nullptr;
    }
}
