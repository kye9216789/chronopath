#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void *Handle;
typedef uint64_t Address;
#define DRIVER(X) \
    X(cuFuncGetAttribute, int *, int, Handle) \
    X(cuInit, unsigned) \
    X(cuDeviceGetCount, int *) \
    X(cuDeviceGetName, char *, int, int) \
    X(cuDeviceTotalMem_v2, size_t *, int) \
    X(cuDeviceGetAttribute, int *, int, int) \
    X(cuDevicePrimaryCtxRetain, Handle *, int) \
    X(cuDevicePrimaryCtxRelease_v2, int) \
    X(cuCtxGetCurrent, Handle *) \
    X(cuCtxGetId, Handle, unsigned long long *) \
    X(cuCtxGetDevice, int *) \
    X(cuCtxPushCurrent_v2, Handle) \
    X(cuCtxPopCurrent_v2, Handle *) \
    X(cuModuleLoadData, Handle *, const void *) \
    X(cuModuleUnload, Handle) \
    X(cuModuleGetFunction, Handle *, Handle, const char *) \
    X(cuMemAlloc_v2, Address *, size_t) \
    X(cuMemFree_v2, Address) \
    X(cuMemcpyHtoD_v2, Address, const void *, size_t) \
    X(cuStreamGetCtx, Handle, Handle *) \
    X(cuMemcpyDtoDAsync_v2, Address, Address, size_t, Handle) \
    X(cuMemcpyDtoH_v2, void *, Address, size_t) \
    X(cuEventCreate, Handle *, unsigned) \
    X(cuEventRecord, Handle, Handle) \
    X(cuEventElapsedTime, float *, Handle, Handle) \
    X(cuEventDestroy_v2, Handle) \
    X(cuStreamGetCaptureInfo_v2, Handle, int *, unsigned long long *, Handle *, const Handle **, size_t *) \
    X(cuLaunchKernel, Handle, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, Handle, void **, void **)
#define COMPILER(X) \
    X(nvrtcCreateProgram, Handle *, const char *, const char *, int, const char **, const char **) \
    X(nvrtcCompileProgram, Handle, int, const char **) \
    X(nvrtcGetProgramLogSize, Handle, size_t *) \
    X(nvrtcGetProgramLog, Handle, char *) \
    X(nvrtcDestroyProgram, Handle *) \
    X(nvrtcGetPTXSize, Handle, size_t *) \
    X(nvrtcGetPTX, Handle, char *)
#define DECLARE(name, ...) static int (*name)(__VA_ARGS__);
DRIVER(DECLARE)
COMPILER(DECLARE)
DECLARE(nvrtcGetCUBINSize, Handle, size_t *)
DECLARE(nvrtcGetCUBIN, Handle, char *)

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static Handle driver, compiler;
static const char *names[] = {"forward", "products", "pack_and_phase_one", "pack_small",
                              "pack_single", "unpack_forward", "pack_vjp", "unpack_vjp",
                              "pack_jvp", "unpack_jvp"};
enum { KERNELS = sizeof(names) / sizeof(*names) };

enum Program { FP32, FP64, REACH32, REACH64, DURATION32, DURATION64, CONE_REACH32, CONE_REACH64, CONE_BARRIER32, CONE_BARRIER64, JERK32, JERK64, SMOOTH64 };

typedef struct Engine {
    enum Program program;
    Handle ctx, module, functions[KERNELS];
    unsigned long long id;
    int device, retained, kernel_count;
    struct Engine *next;
} Engine;
static Engine *cache;
static size_t initializations;

size_t cpc_initializations(void) {
    pthread_mutex_lock(&lock);
    size_t count = initializations;
    pthread_mutex_unlock(&lock);
    return count;
}

static void cleanup(void) {
    while (cache) {
        Engine *e = cache;
        cache = e->next;
        Handle prev;
        unsigned long long id;
        if (!cuCtxGetId(e->ctx, &id) && id == e->id && !cuCtxPushCurrent_v2(e->ctx)) {
            cuModuleUnload(e->module);
            cuCtxPopCurrent_v2(&prev);
        }
        if (e->retained) cuDevicePrimaryCtxRelease_v2(e->device);
        free(e);
    }
}

static Handle discover(const char *wheel) {
    const char *path = getenv("CHRONOPATH_NVRTC_PATH");
    if (path && *path) {
        Handle selected = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!selected)
            fprintf(stderr, "CHRONOPATH_NVRTC_PATH=%s failed to load: %s\n", path, dlerror());
        return selected;
    }
    const char *libs[] = {"libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so", NULL};
    Handle h = NULL;
    for (int i = 0; libs[i] && !h; i++)
        h = dlopen(libs[i], RTLD_NOW | RTLD_NOLOAD);
    if (!h && wheel) h = dlopen(wheel, RTLD_NOW | RTLD_LOCAL);
    for (int i = 0; libs[i] && !h; i++)
        h = dlopen(libs[i], RTLD_NOW | RTLD_LOCAL);
    return h;
}

static int ensure_driver(void) {
    if (driver) return 1;
    Handle lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return 0;
#define LOAD_DRIVER(name, ...) if (!(name = dlsym(lib, #name))) { dlclose(lib); return 0; }
    DRIVER(LOAD_DRIVER)
    driver = lib;
    return 1;
}

static int initialize(const char *wheel) {
    if (compiler) return 1;
    if (!ensure_driver()) return 0;
    int count;
    if (cuInit(0) || cuDeviceGetCount(&count) || !count) return 0;
    Handle lib = discover(wheel);
    if (!lib) return 0;
#define LOAD_NVRTC(name, ...) if (!(name = dlsym(lib, #name))) { dlclose(lib); return 0; }
    COMPILER(LOAD_NVRTC)
    nvrtcGetCUBINSize = dlsym(lib, "nvrtcGetCUBINSize");
    nvrtcGetCUBIN = dlsym(lib, "nvrtcGetCUBIN");
    compiler = lib;
    atexit(cleanup);
    return 1;
}

int cpc_capture_info(Handle stream, int *capturing, unsigned long long *id) {
    pthread_mutex_lock(&lock);
    int ok = ensure_driver();
    pthread_mutex_unlock(&lock);
    if (!ok) return -1;
    Handle ctx = NULL;
    if (cuCtxGetCurrent(&ctx) || !ctx) {
        *capturing = 0;
        *id = 0;
        return 0;
    }
    int status = 0;
    unsigned long long capture_id = 0;
    int rc = cuStreamGetCaptureInfo_v2(stream, &status, &capture_id, NULL, NULL, NULL);
    if (rc) return rc;
    *capturing = status != 0;
    *id = status != 0 ? capture_id : 0;
    return 0;
}

int cpc_available(const char *wheel) {
    pthread_mutex_lock(&lock);
    int ok = initialize(wheel);
    pthread_mutex_unlock(&lock);
    return ok;
}

static const char *smooth_names[] = {"smooth_prepare", "smooth_phase", "smooth_newton",
                                     "smooth_pack", "smooth_product"};

static int compile(Engine *e, const char *src, int cc, int binary) {
    if (binary && (!nvrtcGetCUBINSize || !nvrtcGetCUBIN)) return 0;
    char arch[64];
    snprintf(arch, sizeof arch, "--gpu-architecture=%s_%d", binary ? "sm" : "compute", cc);
    const char *opts[] = {arch, "--std=c++17", "--fmad=false", "--ftz=false",
                          "--prec-div=true", "--prec-sqrt=true"};
    Handle program;
    const char *file = e->program == SMOOTH64 ? "smooth_v2.cu" : e->program >= JERK32 ? "jerk.cu" : e->program >= CONE_REACH32 ? "cone.cu" : e->program >= DURATION32 ? "duration.cu" : e->program >= REACH32 ? "reachability.cu" : e->program == FP64 ? "solver_f64.cu" : "solver.cu";
    if (nvrtcCreateProgram(&program, src, file, 0, NULL, NULL)) return 0;
    int ok = 0;
    size_t n;
    char *data = NULL;
    if (nvrtcCompileProgram(program, sizeof(opts)/sizeof(*opts), opts)) {
        if (!binary && !nvrtcGetProgramLogSize(program, &n) && (data = malloc(n))
            && !nvrtcGetProgramLog(program, data)) fprintf(stderr, "%s\n", data);
    } else if (!(binary ? nvrtcGetCUBINSize : nvrtcGetPTXSize)(program, &n)
               && (data = malloc(n)) && !(binary ? nvrtcGetCUBIN : nvrtcGetPTX)(program, data)
               && !cuModuleLoadData(&e->module, data)) {
        ok = 1;
        for (int i = 0; i < e->kernel_count; i++) {
            const char *symbol = e->program == SMOOTH64 ? smooth_names[i] : e->program >= JERK32 ? (i == 0 ? "jerk_forward" : i == 1 ? "jerk_products" : "batch_reduce") :
                                 e->program >= CONE_BARRIER32 ? (i ? "cone_products" : "cone_barrier") : e->program >= CONE_REACH32 ? "cone_reach" : e->program >= DURATION32 ? "duration" : e->program >= REACH32 ? "reachability" : e->program == FP64 && i == 8 ? "phase_one_f64" : names[i];
            if (cuModuleGetFunction(&e->functions[i], e->module, symbol)) {
                cuModuleUnload(e->module);
                ok = 0;
                break;
            }
        }
    }
    free(data);
    nvrtcDestroyProgram(&program);
    return ok;
}

static Engine *open_program(enum Program program, const char *src, char *name, size_t capacity,
                            uint64_t *limit, int *created, Handle stream, int ordinal, int kernel_count) {
    if (kernel_count < 1 || kernel_count > KERNELS) return NULL;
    pthread_mutex_lock(&lock);
    Handle ctx = NULL, popped;
    Engine *result = NULL;
    int device = 0, retained = 0, major, minor;
    unsigned long long id;
    size_t memory;
    if (!initialize(NULL)) goto done;
    if (stream) {
        if (cuStreamGetCtx(stream, &ctx) || !ctx) goto done;
    } else if (cuCtxGetCurrent(&ctx)) goto done;
    if (!ctx) {
        if (cuDevicePrimaryCtxRetain(&ctx, device)) goto done;
        retained = 1;
    }
    if (cuCtxPushCurrent_v2(ctx)) goto release;
    if (cuCtxGetId(ctx, &id) || cuCtxGetDevice(&device)
        || (stream && device != ordinal)
        || cuDeviceGetName(name, capacity, device) || cuDeviceTotalMem_v2(&memory, device)) goto pop;
    *limit = memory;
    for (Engine *e = cache; e; e = e->next) {
        if (e->ctx == ctx && e->device == device && e->id == id
            && e->program == program && e->kernel_count == kernel_count) {
            result = e;
            if (!e->retained && retained) {
                e->retained = 1;
                retained = 0;
            }
            goto pop;
        }
    }
    if (cuDeviceGetAttribute(&major, 75, device) || cuDeviceGetAttribute(&minor, 76, device)) goto pop;
    Engine *e = calloc(1, sizeof *e);
    if (!e) goto pop;
    e->program = program;
    e->ctx = ctx;
    e->kernel_count = kernel_count;
    e->device = device;
    e->id = id;
    int cc = 10 * major + minor;
    if (!compile(e, src, cc, 1) && !compile(e, src, cc, 0)) {
        free(e);
        goto pop;
    }
    e->retained = retained;
    retained = 0;
    e->next = cache;
    result = cache = e;
    if (program == FP32 || program == FP64) ++initializations;
    *created = 1;
pop:
    cuCtxPopCurrent_v2(&popped);
release:
    if (retained) cuDevicePrimaryCtxRelease_v2(0);
done:
    pthread_mutex_unlock(&lock);
    return result;
}

Engine *cpc_open_stream(const char *src, char *name, size_t capacity, uint64_t *limit, int *created,
                        Handle stream, int ordinal, int kernel_count) {
    return open_program(FP32, src, name, capacity, limit, created, stream, ordinal, kernel_count);
}

Engine *cpc_open_f64(const char *src, uint64_t *limit, int *created, Handle stream, int ordinal) {
    char name[256];
    return open_program(FP64, src, name, sizeof name, limit, created, stream, ordinal, 9);
}

Engine *cpc_open(const char *src, char *name, size_t capacity, uint64_t *limit, int *created) {
    return cpc_open_stream(src, name, capacity, limit, created, NULL, -1, 8);
}

static int enter(Engine *e) {
    unsigned long long id;
    return !cuCtxGetId(e->ctx, &id) && id == e->id && !cuCtxPushCurrent_v2(e->ctx);
}

static int launch(Engine *e, unsigned kernel, unsigned batch, Handle stream, void **args) {
    if (e->program >= JERK32) {
        unsigned nodes = ((unsigned *)args[0])[1];
        unsigned shared = kernel < 2 && nodes <= 256 ? 4 * nodes * sizeof(double) : 0;
        return cuLaunchKernel(e->functions[kernel], batch, 1, 1, 32, 1, 1, shared, stream, args, NULL);
    }
    unsigned threads = batch > 128 ? 128 : ((batch + 31) / 32) * 32;
    return cuLaunchKernel(e->functions[kernel], (batch+threads-1)/threads, 1, 1,
                          threads, 1, 1, 0, stream, args, NULL);
}

int cpc_copy(Engine *e, Address dst, Address src, size_t bytes, Handle stream) {
    Handle popped;
    if (!enter(e)) return -1;
    int rc = cuMemcpyDtoDAsync_v2(dst, src, bytes, stream);
    cuCtxPopCurrent_v2(&popped);
    return rc;
}

int cpc_launch(Engine *e, unsigned kernel, unsigned batch, Handle stream, void **args) {
    Handle popped;
    if (kernel >= (unsigned)e->kernel_count || !batch || batch > 65536 || !enter(e)) return -1;
    int rc = launch(e, kernel, batch, stream, args);
    cuCtxPopCurrent_v2(&popped);
    return rc;
}

typedef struct { Engine *engine; Address data; } State;

State *cpc_state(Engine *e, const void *input, size_t bytes) {
    Handle popped;
    if (!enter(e)) return NULL;
    State *s = calloc(1, sizeof *s);
    if (s) {
        s->engine = e;
        if (cuMemAlloc_v2(&s->data, bytes) || cuMemcpyHtoD_v2(s->data, input, bytes)) {
            if (s->data) cuMemFree_v2(s->data);
            free(s);
            s = NULL;
        }
    }
    cuCtxPopCurrent_v2(&popped);
    return s;
}

void cpc_drop(State *s) {
    Handle popped;
    if (enter(s->engine)) {
        cuMemFree_v2(s->data);
        cuCtxPopCurrent_v2(&popped);
    }
    free(s);
}

double cpc_run(Engine *e, State *state, unsigned mode, unsigned *dims, void *io, size_t bytes) {
    if (!enter(e)) return -1;
    Handle start = NULL, stop = NULL, popped;
    Address output = 0;
    void *args[] = {&state->data, &output, dims};
    float ms = -1;
    if (cuMemAlloc_v2(&output, bytes) || cuMemcpyHtoD_v2(output, io, bytes)
        || cuEventCreate(&start, 0) || cuEventCreate(&stop, 0)
        || cuEventRecord(start, NULL) || launch(e, mode, dims[0], NULL, args)
        || cuEventRecord(stop, NULL) || cuMemcpyDtoH_v2(io, output, bytes)
        || cuEventElapsedTime(&ms, start, stop)) ms = -1;
    if (start) cuEventDestroy_v2(start);
    if (stop) cuEventDestroy_v2(stop);
    if (output) cuMemFree_v2(output);
    cuCtxPopCurrent_v2(&popped);
    return ms / 1000.;
}

int cpc_phase_one_f64(State *state, const unsigned *dims, double *output, size_t bytes) {
    Engine *e = state->engine;
    Handle popped;
    if (e->program != FP64 || !dims[0] || dims[0] > 65536 || !enter(e)) return -1;
    void *args[] = {&state->data, (void *)dims};
    int rc = launch(e, 8, dims[0], NULL, args);
    if (!rc) rc = cuMemcpyDtoH_v2(output, state->data, bytes);
    cuCtxPopCurrent_v2(&popped);
    return rc;
}

Engine *cpc_open_reach(const char *src, int fp32, Handle stream, int ordinal) {
    char name[256];
    uint64_t limit;
    int created;
    return open_program(fp32 ? REACH32 : REACH64, src, name, sizeof name, &limit,
                        &created, stream, ordinal, 1);
}
Engine *cpc_open_duration(const char *src, int fp32, Handle stream, int ordinal) {
    char name[256];
    uint64_t limit;
    int created;
    return open_program(fp32 ? DURATION32 : DURATION64, src, name, sizeof name, &limit,
                        &created, stream, ordinal, 1);
}

Engine *cpc_open_cone(const char *src, int fp32, int barrier, Handle stream, int ordinal) {
    char name[256];
    uint64_t limit;
    int created;
    enum Program program = barrier ? (fp32 ? CONE_BARRIER32 : CONE_BARRIER64)
                                   : (fp32 ? CONE_REACH32 : CONE_REACH64);
    return open_program(program, src, name, sizeof name, &limit, &created, stream, ordinal, 1 + barrier);
}

Engine *cpc_open_jerk(const char *src, int fp32, Handle stream, int ordinal) {
    char name[256];
    uint64_t limit;
    int created;
    return open_program(fp32 ? JERK32 : JERK64, src, name, sizeof name, &limit,
                        &created, stream, ordinal, 3);
}

int cpc_jerk_attributes(Engine *e, int kernel, int *out) {
    Handle popped;
    if (kernel < 0 || kernel >= e->kernel_count || !enter(e)) return -1;
    Handle f = e->functions[kernel];
    int rc = cuFuncGetAttribute(out, 4, f) || cuFuncGetAttribute(out+1, 1, f)
             || cuFuncGetAttribute(out+2, 3, f);
    cuCtxPopCurrent_v2(&popped);
    return rc;
}

Engine *cpc_open_smooth(const char *src, Handle stream, int ordinal) {
    char name[256];
    uint64_t limit;
    int created;
    return open_program(SMOOTH64, src, name, sizeof name, &limit, &created, stream, ordinal,
                        sizeof smooth_names / sizeof *smooth_names);
}

int cpc_smooth_launch(Engine *e, Handle stream, unsigned batch, int products, void *args) {
    Handle ctx, popped;
    if (!stream || cuStreamGetCtx(stream, &ctx) || ctx != e->ctx || !enter(e)) return -1;
    int rc = 0;
    for (int i = 0; i < e->kernel_count && !rc; i++) {
        if (i && (i == 4) != (products & 1)) continue;
        int spans = (products & 2) && (i == 2 || i == 4);
        rc = cuLaunchKernel(e->functions[i], spans ? batch : (batch + 63) / 64, 1, 1,
                            spans ? 128 : 64, 1, 1, 0, stream, &args, NULL);
    }
    cuCtxPopCurrent_v2(&popped);
    return rc;
}

int cpc_smooth_owned(Engine *e, void *args, unsigned batch, int products, Address *slots,
                     const void **inputs, void **outputs, const size_t *bytes) {
    Handle stream = NULL, popped;
    int (*create)(Handle *, unsigned) = dlsym(driver, "cuStreamCreate");
    int (*destroy)(Handle) = dlsym(driver, "cuStreamDestroy_v2");
    int (*sync)(Handle) = dlsym(driver, "cuStreamSynchronize");
    int (*upload)(Address, const void *, size_t, Handle) = dlsym(driver, "cuMemcpyHtoDAsync_v2");
    int (*download)(void *, Address, size_t, Handle) = dlsym(driver, "cuMemcpyDtoHAsync_v2");
    if (!create || !destroy || !sync || !upload || !download || !enter(e)) return -1;
    int rc = create(&stream, 1);
    for (unsigned i = 0; !rc && i < 9; i++) {
        if (!bytes[i]) continue;
        rc = cuMemAlloc_v2(&slots[i], bytes[i]);
        if (!rc && inputs[i])
            rc = upload(slots[i], inputs[i], bytes[i], stream);
    }
    if (!rc) rc = cpc_smooth_launch(e, stream, batch, products, args);
    for (unsigned i = 0; !rc && i < 9; i++)
        if (outputs[i]) rc = download(outputs[i], slots[i], bytes[i], stream);
    if (stream && sync(stream)) rc = -1;
    for (unsigned i = 0; i < 9; i++)
        if (slots[i] && cuMemFree_v2(slots[i])) rc = -1;
    if (stream && destroy(stream)) rc = -1;
    cuCtxPopCurrent_v2(&popped);
    return rc;
}
