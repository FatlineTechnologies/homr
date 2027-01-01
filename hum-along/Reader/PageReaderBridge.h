// Objective-C face of the C++ page reader (Reader/homr), for Swift. No OpenCV types here, so
// the bridging header works on every SDK; the .mm is only built for devices (see project.yml).
#import <CoreGraphics/CoreGraphics.h>
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// A notehead the page reader found on a staff, for the shape check (StaffImage.Notehead).
@interface SLNotehead : NSObject
/// Centre, in photo points (as SLReadStaff.grid).
@property(nonatomic, readonly) CGPoint page;
/// Staff line spacing there, in photo points.
@property(nonatomic, readonly) double unit;
/// On the bass half of a grand staff.
@property(nonatomic, readonly) BOOL lower;
/// Staff position: 1 = bottom line, 2 = the space above it, ...
@property(nonatomic, readonly) NSInteger position;
/// 32 × 32 grayscale picture of it, row-major.
@property(nonatomic, readonly) NSData* crop;
/// From the ink, for the rhythm check: 1 a stem up, -1 down, 0 none; flags or beams on it; a dot.
@property(nonatomic, readonly) NSInteger stem;
@property(nonatomic, readonly) NSInteger flags;
@property(nonatomic, readonly) BOOL dotted;
/// A second voice on it (1) or beside it a step down (2), by the stems.
@property(nonatomic, readonly) NSInteger second;
/// A step up (1) or down (-1) it may belong instead, with its picture there; 0 and nil if none.
@property(nonatomic, readonly) NSInteger other;
@property(nonatomic, readonly, nullable) NSData* otherCrop;
@end

@interface SLReadStaff : NSObject
/// 256 × 1280 grayscale, row-major.
@property(nonatomic, readonly) NSData* pixels;
/// The same with the noteheads drawn round; nil if that failed.
@property(nonatomic, readonly, nullable) NSData* roundPixels;
@property(nonatomic, readonly) NSInteger system;
@property(nonatomic, readonly) NSInteger index;
@property(nonatomic, readonly) NSInteger staffInSystem;
@property(nonatomic, readonly) BOOL isGrandStaff;
/// Photo points for staff-image points every 64 px: 5 rows (y = 0…256) × 21 columns (x = 0…1280),
/// row-major, as CGPoint values.
@property(nonatomic, readonly) NSArray<NSValue*>* grid;
@property(nonatomic, readonly) NSArray<SLNotehead*>* noteheads;
@end

@interface SLPageReader : NSObject
/// `segnet` is homr's segmentation model (App/Models/segnet.mlpackage).
- (instancetype)initWithSegnet:(MLModel*)segnet;
/// Staffs on the photo, top to bottom; `log` gets what was found. `middle`: where the hymn's title is centred, as a part of the
/// width, or 0: only the page under it is read.
- (nullable NSArray<SLReadStaff*>*)readImage:(CGImageRef)image
                                      middle:(double)middle
                                         log:(NSString* _Nullable* _Nullable)log
                                       error:(NSError**)error;
@end

NS_ASSUME_NONNULL_END
