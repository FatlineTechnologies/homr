// Objective-C face of the C++ page reader (Reader/homr), for Swift. No OpenCV types here, so
// the bridging header works on every SDK; the .mm is only built for devices (see project.yml).
#import <CoreGraphics/CoreGraphics.h>
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

@interface SLReadStaff : NSObject
/// 256 × 1280 grayscale, row-major.
@property(nonatomic, readonly) NSData* pixels;
@property(nonatomic, readonly) NSInteger system;
@property(nonatomic, readonly) NSInteger index;
@property(nonatomic, readonly) NSInteger staffInSystem;
@property(nonatomic, readonly) BOOL isGrandStaff;
/// Photo points for staff-image points every 64 px: 5 rows (y = 0…256) × 21 columns (x = 0…1280),
/// row-major, as CGPoint values.
@property(nonatomic, readonly) NSArray<NSValue*>* grid;
@end

@interface SLPageReader : NSObject
/// `segnet` is homr's segmentation model (App/Models/segnet.mlpackage).
- (instancetype)initWithSegnet:(MLModel*)segnet;
/// Staffs on the photo, top to bottom; `log` gets what was found.
- (nullable NSArray<SLReadStaff*>*)readImage:(CGImageRef)image
                                         log:(NSString* _Nullable* _Nullable)log
                                       error:(NSError**)error;
@end

NS_ASSUME_NONNULL_END
