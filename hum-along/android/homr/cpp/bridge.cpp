// The page reader's JNI face, as Reader/PageReaderBridge.mm is its Objective-C one: BGR pixels in,
// straightened staffs with their grids and noteheads out. Segnet runs in Kotlin (ca.fatline.humalong.homr.Segnet).
#include <jni.h>
#include <opencv2/core.hpp>
#include "homr/reader.hpp"

namespace {

/// A Java exception is waiting (segnet failed, or the reading was cancelled): leave read_page.
struct JavaThrew {};

const size_t TILE = size_t(3) * 320 * 320, CLASSES = size_t(320) * 320;

homr::SegnetRunner kotlin_runner(JNIEnv* env, jobject segnet) {
    jmethodID classes = env->GetMethodID(env->GetObjectClass(segnet), "classes", "([F)[B");
    if (!classes) throw JavaThrew();
    return [=](const std::vector<std::vector<float>>& batch) {
        std::vector<std::vector<uint8_t>> out;
        for (auto& tile : batch) {
            jfloatArray in = env->NewFloatArray(jsize(TILE));
            if (!in) throw JavaThrew();
            env->SetFloatArrayRegion(in, 0, jsize(TILE), tile.data());
            auto res = static_cast<jbyteArray>(env->CallObjectMethod(segnet, classes, in));
            if (env->ExceptionCheck()) throw JavaThrew();
            std::vector<uint8_t> cls(CLASSES);
            env->GetByteArrayRegion(res, 0, jsize(CLASSES), reinterpret_cast<jbyte*>(cls.data()));
            if (env->ExceptionCheck()) throw JavaThrew();
            env->DeleteLocalRef(in);
            env->DeleteLocalRef(res);
            out.push_back(std::move(cls));
        }
        return out;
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
    JNIEnv* env, jobject, jbyteArray bgr, jint width, jint height, jobject segnet, jobject out) {
    try {
        cv::Mat image(height, width, CV_8UC3);
        if (env->GetArrayLength(bgr) != jsize(image.total() * 3)) throw std::runtime_error("pixels don't match the size");
        env->GetByteArrayRegion(bgr, 0, jsize(image.total() * 3), reinterpret_cast<jbyte*>(image.data));
        homr::SegnetRunner runner = kotlin_runner(env, segnet);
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
        env->ThrowNew(env->FindClass("java/lang/RuntimeException"), e.what());
        return nullptr;
    }
}
