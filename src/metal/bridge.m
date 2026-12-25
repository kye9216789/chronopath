#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

// Rust owns each retained handle. No mappings outlive a synchronous dispatch.
@interface CPDevice : NSObject
@property(strong) id<MTLCommandQueue> queue;
@property(strong) NSArray<id<MTLComputePipelineState>> *pipes;
@end
@implementation CPDevice
@end

void *cp_open(const char *source, char *name, size_t capacity, uint64_t *limit) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return NULL;
        CPDevice *ctx = [CPDevice new];
        ctx.queue = [device newCommandQueue];
        if (!ctx.queue) return NULL;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.fastMathEnabled = NO;
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error];
        if (!lib) { NSLog(@"%@",error); return NULL; }
        NSMutableArray *pipes = [NSMutableArray new];
        for (NSString *entry in @[@"forward",@"products"]) {
            id<MTLFunction> fn = [lib newFunctionWithName:entry];
            if (!fn) return NULL;
            id<MTLComputePipelineState> pipe = [device newComputePipelineStateWithFunction:fn error:&error];
            if (!pipe) { NSLog(@"%@",error); return NULL; }
            [pipes addObject:pipe];
        }
        ctx.pipes = pipes;
        snprintf(name,capacity,"%s",device.name.UTF8String);
        *limit = device.recommendedMaxWorkingSetSize;
        return (__bridge_retained void *)ctx;
    }
}
void cp_drop(void *p) { @autoreleasepool { (void)CFBridgingRelease(p); } }
void *cp_state(void *handle,const float *data,size_t bytes) {
    @autoreleasepool {
        CPDevice *ctx = (__bridge CPDevice *)handle;
        id<MTLBuffer> buffer = [ctx.queue.device newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
        return (__bridge_retained void *)buffer;
    }
}
double cp_run(void *handle,void *state,unsigned mode,const unsigned *dims,float *io,size_t bytes) {
    @autoreleasepool {
        CPDevice *ctx = (__bridge CPDevice *)handle;
        id<MTLBuffer> data = (__bridge id<MTLBuffer>)state;
        id<MTLBuffer> output = [ctx.queue.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!output) return -1;
        if (mode) memcpy(output.contents,io,bytes);
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -1;
        id<MTLComputePipelineState> pipe = ctx.pipes[mode];
        [enc setComputePipelineState:pipe];
        [enc setBuffer:data offset:0 atIndex:0];
        [enc setBuffer:output offset:0 atIndex:1];
        [enc setBytes:dims length:4*sizeof(unsigned) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(dims[0],1,1) threadsPerThreadgroup:MTLSizeMake(MIN(dims[0],pipe.threadExecutionWidth),1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status!=MTLCommandBufferStatusCompleted) { NSLog(@"%@",cmd.error); return -1; }
        memcpy(io,output.contents,bytes);
        return cmd.GPUEndTime-cmd.GPUStartTime;
    }
}
