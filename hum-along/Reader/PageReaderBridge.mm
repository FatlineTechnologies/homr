#import "PageReaderBridge.h"
#import <UIKit/UIKit.h>  // NSValue valueWithCGPoint:
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include "homr/reader.hpp"

@implementation SLNotehead {
@public
    CGPoint _page;
    double _unit;
    BOOL _lower;
    NSInteger _position;
    NSData* _crop;
    NSInteger _stem;
    NSInteger _flags;
    BOOL _dotted;
    NSInteger _second;
    NSInteger _other;
    NSData* _otherCrop;
}
- (CGPoint)page { return _page; }
- (double)unit { return _unit; }
- (BOOL)lower { return _lower; }
- (NSInteger)position { return _position; }
- (NSData*)crop { return _crop; }
- (NSInteger)stem { return _stem; }
- (NSInteger)flags { return _flags; }
- (BOOL)dotted { return _dotted; }
- (NSInteger)second { return _second; }
- (NSInteger)other { return _other; }
- (NSData*)otherCrop { return _otherCrop; }
@end

@implementation SLReadStaff {
@public
    NSData* _pixels;
    NSData* _roundPixels;
    NSInteger _system, _index, _staffInSystem;
    BOOL _isGrandStaff;
    NSArray<NSValue*>* _grid;
    NSArray<SLNotehead*>* _noteheads;
}
- (NSData*)pixels { return _pixels; }
- (nullable NSData*)roundPixels { return _roundPixels; }
- (NSInteger)system { return _system; }
- (NSInteger)index { return _index; }
- (NSInteger)staffInSystem { return _staffInSystem; }
- (BOOL)isGrandStaff { return _isGrandStaff; }
- (NSArray<NSValue*>*)grid { return _grid; }
- (NSArray<SLNotehead*>*)noteheads { return _noteheads; }
@end

/// Runs segnet tile by tile; argmax over the 6 classes (first maximum, like np.argmax).
static homr::SegnetRunner CoreMLRunner(MLModel* model) {
    return [model](const std::vector<std::vector<float>>& batch) {
        std::vector<std::vector<uint8_t>> out;
        for (auto& tile : batch) {
            @autoreleasepool {
                NSError* err = nil;
                MLMultiArray* in = [[MLMultiArray alloc] initWithShape:@[@1, @3, @320, @320]
                                                              dataType:MLMultiArrayDataTypeFloat32 error:&err];
                if (!in) throw std::runtime_error("segnet input");
                memcpy(in.dataPointer, tile.data(), tile.size() * sizeof(float));
                MLDictionaryFeatureProvider* fp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"input": in} error:&err];
                id<MLFeatureProvider> res = [model predictionFromFeatures:fp error:&err];
                if (!res) throw std::runtime_error(err.localizedDescription.UTF8String ?: "segnet");
                MLMultiArray* o = [res featureValueForName:@"output"].multiArrayValue;
                std::vector<uint8_t> cls(320 * 320);
                uint8_t* cp = cls.data();
                long cs = o.strides[1].longValue, ys = o.strides[2].longValue, xs = o.strides[3].longValue;
                BOOL half = o.dataType == MLMultiArrayDataTypeFloat16;
                [o getBytesWithHandler:^(const void* bytes, NSInteger size) {
                    for (int y = 0; y < 320; y++)
                        for (int x = 0; x < 320; x++) {
                            float best = -1e30f;
                            int arg = 0;
                            for (int c = 0; c < 6; c++) {
                                long i = c * cs + y * ys + x * xs;
                                float v = half ? float(((const _Float16*)bytes)[i]) : ((const float*)bytes)[i];
                                if (v > best) {
                                    best = v;
                                    arg = c;
                                }
                            }
                            cp[y * 320 + x] = uint8_t(arg);
                        }
                    (void)size;
                }];
                out.push_back(std::move(cls));
            }
        }
        return out;
    };
}

/// CGImage → 8-bit BGR, as cv2.imread gives.
static cv::Mat BGRFromCGImage(CGImageRef image) {
    size_t w = CGImageGetWidth(image), h = CGImageGetHeight(image);
    cv::Mat rgba((int)h, (int)w, CV_8UC4);
    // Keep the photo's own colour values, as cv2.imread does (it ignores colour profiles):
    // drawing into the image's own RGB space converts nothing. iPhone photos are Display P3.
    CGColorSpaceRef own = CGImageGetColorSpace(image);
    CGColorSpaceRef cs = own && CGColorSpaceGetModel(own) == kCGColorSpaceModelRGB ? CGColorSpaceRetain(own)
                                                                                   : CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(rgba.data, w, h, 8, rgba.step[0], cs,
                                             (CGBitmapInfo)kCGImageAlphaNoneSkipLast);
    CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), image);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    cv::Mat bgr;
    cv::cvtColor(rgba, bgr, cv::COLOR_RGBA2BGR);
    return bgr;
}

@implementation SLPageReader {
    MLModel* _segnet;
}

- (instancetype)initWithSegnet:(MLModel*)segnet {
    if ((self = [super init])) _segnet = segnet;
    return self;
}

- (NSArray<SLReadStaff*>*)readImage:(CGImageRef)image middle:(double)middle log:(NSString**)log error:(NSError**)error {
    try {
        homr::PageResult res = homr::read_page(BGRFromCGImage(image), CoreMLRunner(_segnet), middle);
        if (log) *log = [NSString stringWithUTF8String:res.log.c_str()];
        NSMutableArray* out = [NSMutableArray array];
        for (auto& s : res.staffs) {
            SLReadStaff* r = [SLReadStaff new];
            cv::Mat img = s.image.isContinuous() ? s.image : s.image.clone();
            r->_pixels = [NSData dataWithBytes:img.data length:img.total()];
            if (!s.round_image.empty()) {
                cv::Mat round = s.round_image.isContinuous() ? s.round_image : s.round_image.clone();
                r->_roundPixels = [NSData dataWithBytes:round.data length:round.total()];
            }
            r->_system = s.system;
            r->_index = s.index;
            r->_staffInSystem = s.staff_in_system;
            r->_isGrandStaff = s.is_grandstaff;
            NSMutableArray* g = [NSMutableArray array];
            for (auto& row : s.grid)
                for (auto& p : row) [g addObject:[NSValue valueWithCGPoint:CGPointMake(p.x, p.y)]];
            r->_grid = g;
            NSMutableArray* heads = [NSMutableArray array];
            for (auto& h : s.noteheads) {
                SLNotehead* n = [SLNotehead new];
                n->_page = CGPointMake(h.page.x, h.page.y);
                n->_unit = h.unit;
                n->_lower = h.lower;
                n->_position = h.position;
                n->_crop = [NSData dataWithBytes:h.crop.data() length:h.crop.size()];
                n->_stem = h.stem;
                n->_flags = h.flags;
                n->_dotted = h.dotted;
                n->_second = h.second;
                n->_other = h.other;
                if (h.other) n->_otherCrop = [NSData dataWithBytes:h.other_crop.data() length:h.other_crop.size()];
                [heads addObject:n];
            }
            r->_noteheads = heads;
            [out addObject:r];
        }
        return out;
    } catch (const std::exception& e) {
        if (error)
            *error = [NSError errorWithDomain:@"SongLeader.PageReader" code:1
                                     userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithUTF8String:e.what()]}];
        return nil;
    }
}

@end
