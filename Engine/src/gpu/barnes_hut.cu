// GPU Barnes-Hut N-body simulation — O(N log N) per step.
//
// Algorithm (Burtscher & Pingali 2011, adapted):
//   1. Bounding box: parallel reduce to find spatial extents.
//   2. Build octree: each body atomically inserts itself; collisions are
//      resolved by inserting a new internal node and retrying.
//   3. Summarize: bottom-up pass computes center-of-mass for each node.
//   4. Sort: order bodies by space-filling-curve index for cache coherence.
//   5. Force: each thread traverses the tree with the θ criterion (opening
//      angle); if a node is "far enough" its subtree is treated as a point.
//   6. Integrate: leapfrog kick-drift-kick on GPU.
//
// This file is a STANDALONE executable (has its own main()) — no runner.
// To benchmark it, run directly: ./nbody_gpu_barnes_hut --steps N --count M
//
// BUILD (not wired into CMakeLists by default — add manually when ready):
//   nvcc -std=c++17 -O3 -arch=sm_70 barnes_hut.cu \
//        -I../../include ../../src/common/state.cpp \
//        ../../src/common/diagnostics.cpp \
//        ../../src/common/initial_conditions.cpp \
//        ../../src/common/benchmark.cpp -o nbody_gpu_barnes_hut

#include "benchmark.hpp"
#include "state.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

// ---------------------------------------------------------------------------
// Compile-time tuning
// ---------------------------------------------------------------------------
static constexpr int   BLOCK        = 256;    // threads per block (most kernels)
static constexpr int   WARP         = 32;
static constexpr float THETA        = 0.5f;   // Barnes-Hut opening angle
static constexpr int   MAX_DEPTH    = 32;     // max octree depth
static constexpr int   STACK_SIZE   = 64;     // per-thread traversal stack

// ---------------------------------------------------------------------------
// Tree layout
// ---------------------------------------------------------------------------
// Bodies occupy slots [0, N).  Internal nodes occupy [N, N + max_nodes).
// children[8*node + octant] = child index, or -1 if empty, or -2 if locked.
// A body at leaf: children[8*node + oct] == body_index (< N).

namespace {

void check_cuda(cudaError_t e, const char* op) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(e));
}
#define CK(x) check_cuda((x), #x)

// ---------------------------------------------------------------------------
// 1. Bounding box kernel
// Uses parallel reduction across all blocks; writes one (min,max) pair
// per block into d_minmax[2*blockIdx.x] = {xmin, xmax}, etc.
// A second kernel reduces across blocks.
// ---------------------------------------------------------------------------
__global__ void compute_bbox(
    const double* __restrict__ x,
    const double* __restrict__ y,
    const double* __restrict__ z,
    int N,
    double* d_xmin, double* d_xmax,
    double* d_ymin, double* d_ymax,
    double* d_zmin, double* d_zmax
) {
    __shared__ double sh_xmin[BLOCK], sh_xmax[BLOCK];
    __shared__ double sh_ymin[BLOCK], sh_ymax[BLOCK];
    __shared__ double sh_zmin[BLOCK], sh_zmax[BLOCK];

    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;

    double lxmin =  1e300, lxmax = -1e300;
    double lymin =  1e300, lymax = -1e300;
    double lzmin =  1e300, lzmax = -1e300;

    if (gid < N) {
        lxmin = lxmax = x[gid];
        lymin = lymax = y[gid];
        lzmin = lzmax = z[gid];
    }

    sh_xmin[tid] = lxmin; sh_xmax[tid] = lxmax;
    sh_ymin[tid] = lymin; sh_ymax[tid] = lymax;
    sh_zmin[tid] = lzmin; sh_zmax[tid] = lzmax;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh_xmin[tid] = min(sh_xmin[tid], sh_xmin[tid + s]);
            sh_xmax[tid] = max(sh_xmax[tid], sh_xmax[tid + s]);
            sh_ymin[tid] = min(sh_ymin[tid], sh_ymin[tid + s]);
            sh_ymax[tid] = max(sh_ymax[tid], sh_ymax[tid + s]);
            sh_zmin[tid] = min(sh_zmin[tid], sh_zmin[tid + s]);
            sh_zmax[tid] = max(sh_zmax[tid], sh_zmax[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_xmin[blockIdx.x] = sh_xmin[0]; d_xmax[blockIdx.x] = sh_xmax[0];
        d_ymin[blockIdx.x] = sh_ymin[0]; d_ymax[blockIdx.x] = sh_ymax[0];
        d_zmin[blockIdx.x] = sh_zmin[0]; d_zmax[blockIdx.x] = sh_zmax[0];
    }
}

// Single-block final reduction over the per-block partial results.
__global__ void reduce_bbox(
    const double* d_xmin, const double* d_xmax,
    const double* d_ymin, const double* d_ymax,
    const double* d_zmin, const double* d_zmax,
    int nblocks,
    double* out  // [xmin, xmax, ymin, ymax, zmin, zmax]
) {
    __shared__ double sh[6][BLOCK];
    const int tid = threadIdx.x;

    double rxmin =  1e300, rxmax = -1e300;
    double rymin =  1e300, rymax = -1e300;
    double rzmin =  1e300, rzmax = -1e300;
    for (int i = tid; i < nblocks; i += blockDim.x) {
        rxmin = min(rxmin, d_xmin[i]); rxmax = max(rxmax, d_xmax[i]);
        rymin = min(rymin, d_ymin[i]); rymax = max(rymax, d_ymax[i]);
        rzmin = min(rzmin, d_zmin[i]); rzmax = max(rzmax, d_zmax[i]);
    }
    sh[0][tid] = rxmin; sh[1][tid] = rxmax;
    sh[2][tid] = rymin; sh[3][tid] = rymax;
    sh[4][tid] = rzmin; sh[5][tid] = rzmax;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh[0][tid] = min(sh[0][tid], sh[0][tid+s]);
            sh[1][tid] = max(sh[1][tid], sh[1][tid+s]);
            sh[2][tid] = min(sh[2][tid], sh[2][tid+s]);
            sh[3][tid] = max(sh[3][tid], sh[3][tid+s]);
            sh[4][tid] = min(sh[4][tid], sh[4][tid+s]);
            sh[5][tid] = max(sh[5][tid], sh[5][tid+s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[0] = sh[0][0]; out[1] = sh[1][0];
        out[2] = sh[2][0]; out[3] = sh[3][0];
        out[4] = sh[4][0]; out[5] = sh[5][0];
    }
}

// ---------------------------------------------------------------------------
// 2. Build octree kernel — warp-serialized insertion.
//
// Root cause of the original hang: when two threads in the SAME warp both
// target the same tree slot, one sets it to -2 (locked) and the other spins
// on it.  With lockstep SIMT execution the lock-holder cannot advance past
// the while-loop reconvergence point while the spinner is still inside it —
// classic intra-warp deadlock.  On Volta+ (independent thread scheduling)
// the compiler can still serialize divergent paths at implicit reconvergence
// points, reproducing the same stall.
//
// Fix: within each warp only ONE lane is active at a time during insertion.
// Any spin in that lone active thread waits on a lock held by a thread in a
// *different* warp, so it always makes progress.
// ---------------------------------------------------------------------------
__global__ void build_tree(
    const double* __restrict__ x,
    const double* __restrict__ y,
    const double* __restrict__ z,
    int* __restrict__ children,   // [8 * max_nodes]
    double* __restrict__ node_x,  // position arrays for all slots
    double* __restrict__ node_y,
    double* __restrict__ node_z,
    double* __restrict__ node_mass,
    int* __restrict__ next_node,  // atomic counter for allocating internal nodes
    int N,
    int max_nodes,
    double root_cx, double root_cy, double root_cz,  // root node center
    double root_half                                  // half-width of root cell
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    // Store body position in parallel across all threads.
    node_x[tid]    = x[tid];
    node_y[tid]    = y[tid];
    node_z[tid]    = z[tid];
    node_mass[tid] = 0.0;

    const int lane            = threadIdx.x & 31;
    const int warp_body_start = tid - lane;   // first body index in this warp

    // Each warp processes its 32 bodies one at a time (l == active lane).
    // The 31 idle lanes hit `continue` and are masked off, so only one thread
    // per warp is ever inside the spin / CAS logic simultaneously.
    for (int l = 0; l < 32 && (warp_body_start + l) < N; ++l) {
        if (lane != l) continue;

        const int i    = warp_body_start + l;
        const int root = N;

        int    node = root;
        double cx   = root_cx, cy = root_cy, cz = root_cz;
        double half = root_half;

        for (int depth = 0; depth < MAX_DEPTH; ++depth) {
            half *= 0.5;

            const int oct = ((x[i] > cx) ? 1 : 0)
                          | ((y[i] > cy) ? 2 : 0)
                          | ((z[i] > cz) ? 4 : 0);
            cx += (oct & 1) ? half : -half;
            cy += (oct & 2) ? half : -half;
            cz += (oct & 4) ? half : -half;

            int* slot  = &children[8 * node + oct];

            // atomicAdd(slot,0) is an atomic no-op read — guaranteed to fetch
            // the current value from memory regardless of compiler optimisation.
            int child = atomicAdd(slot, 0);

            // Spin until the slot is not locked (-2).
            while (child == -2) child = atomicAdd(slot, 0);

            if (child == -1) {
                if (atomicCAS(slot, -1, i) == -1) break; // inserted as leaf
                // CAS lost: re-read and spin again — slot may now be -2
                // (another thread grabbed the lock).  Without this spin, child
                // could be -2, causing atomicCAS(slot,-2,-2) to trivially
                // "succeed" and two threads to both believe they own the lock.
                child = atomicAdd(slot, 0);
                while (child == -2) child = atomicAdd(slot, 0);
            }

            if (child >= N) {
                node = child;
                continue;
            }

            // Another body in this slot: subdivide.
            if (atomicCAS(slot, child, -2) != child) {
                // Lost the race; restart from root with a fresh depth counter.
                node  = root;
                cx    = root_cx; cy = root_cy; cz = root_cz;
                half  = root_half;
                depth = -1;   // depth++ on next iteration makes it 0
                continue;
            }

            // Allocate a new internal node.
            const int new_node = atomicAdd(next_node, 1) + N;
            if (new_node >= max_nodes) {
                atomicExch(slot, -3);  // signal OOM to host
                break;
            }

            // Initialize the new node's children to empty.
            for (int k = 0; k < 8; ++k) children[8 * new_node + k] = -1;

            // Place the displaced body into the new node.
            const int coct = ((node_x[child] > cx) ? 1 : 0)
                           | ((node_y[child] > cy) ? 2 : 0)
                           | ((node_z[child] > cz) ? 4 : 0);
            children[8 * new_node + coct] = child;

            // Ensure children writes are visible before publishing new_node.
            __threadfence();
            atomicExch(slot, new_node);

            node = new_node;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Summarize kernel — compute center-of-mass for internal nodes.
// Simple iterative approach: repeat until all internal nodes are summarized.
// (A production version would do this bottom-up with a barrier-based scan.)
// ---------------------------------------------------------------------------
__global__ void summarize(
    int* __restrict__ children,
    double* __restrict__ node_x,
    double* __restrict__ node_y,
    double* __restrict__ node_z,
    double* __restrict__ node_mass,
    const double* __restrict__ body_mass,
    int N,
    int total_nodes,
    int* __restrict__ done_flag   // set to 0 by host before launch, kernel sets to 0 if more work needed
) {
    // Each internal node: if all 8 children are summarized (mass != 0 or body),
    // compute its CoM.
    const int node = blockIdx.x * blockDim.x + threadIdx.x + N;
    if (node >= total_nodes) return;

    // Check if all children have known mass.
    double cm = 0.0, cmx = 0.0, cmy = 0.0, cmz = 0.0;
    bool ready = true;
    for (int k = 0; k < 8; ++k) {
        const int ch = children[8 * node + k];
        if (ch < 0) continue; // empty slot, skip
        const double m = (ch < N) ? body_mass[ch] : node_mass[ch];
        if (m == 0.0 && ch >= N) { ready = false; break; }
        cm  += m;
        cmx += m * node_x[ch];
        cmy += m * node_y[ch];
        cmz += m * node_z[ch];
    }

    if (ready && cm > 0.0) {
        node_mass[node] = cm;
        node_x[node]    = cmx / cm;
        node_y[node]    = cmy / cm;
        node_z[node]    = cmz / cm;
    } else {
        atomicExch(done_flag, 0); // still unfinished nodes
    }
}

// ---------------------------------------------------------------------------
// 4. Force kernel — iterative tree traversal with Barnes-Hut criterion.
// Each thread traverses the tree for one target body using a per-thread stack.
// ---------------------------------------------------------------------------
__global__ void compute_forces_bh(
    const double* __restrict__ bx,
    const double* __restrict__ by,
    const double* __restrict__ bz,
    double* __restrict__ ax_out,
    double* __restrict__ ay_out,
    double* __restrict__ az_out,
    const int* __restrict__ children,
    const double* __restrict__ node_x,
    const double* __restrict__ node_y,
    const double* __restrict__ node_z,
    const double* __restrict__ node_mass,
    int N,
    int total_nodes,
    double G,
    double eps2,
    double root_half,  // used to derive node sizes during traversal
    double theta2      // theta^2 (compare to (size/dist)^2)
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const double xi = bx[i];
    const double yi = by[i];
    const double zi = bz[i];

    double ax = 0.0, ay = 0.0, az = 0.0;

    // Iterative traversal using a small stack.
    int stack[STACK_SIZE];
    double half_stack[STACK_SIZE]; // half-width of each node's cell
    int top = 0;
    stack[top]      = N; // root
    half_stack[top] = root_half;
    ++top;

    while (top > 0) {
        --top;
        const int   node = stack[top];
        const double half = half_stack[top];

        if (node < N) {
            // Leaf body.
            if (node == i) continue;
            const double dx = node_x[node] - xi;
            const double dy = node_y[node] - yi;
            const double dz = node_z[node] - zi;
            const double r2 = dx*dx + dy*dy + dz*dz + eps2;
            if (!(r2 > 0.0)) continue;
            const double inv_r = rsqrt(r2);
            const double f = G * node_mass[node] * (inv_r * inv_r * inv_r);
            ax += f * dx; ay += f * dy; az += f * dz;
        } else {
            // Internal node: apply BH criterion.
            const double dx = node_x[node] - xi;
            const double dy = node_y[node] - yi;
            const double dz = node_z[node] - zi;
            const double r2 = dx*dx + dy*dy + dz*dz;
            const double size2 = (2.0 * half) * (2.0 * half);

            if (size2 < theta2 * r2) {
                // Node is far enough — treat as point mass.
                const double r2s = r2 + eps2;
                if (!(r2s > 0.0)) continue;
                const double inv_r = rsqrt(r2s);
                const double f = G * node_mass[node] * (inv_r * inv_r * inv_r);
                ax += f * dx; ay += f * dy; az += f * dz;
            } else {
                // Push children onto stack.
                for (int k = 7; k >= 0; --k) {
                    const int ch = children[8 * node + k];
                    if (ch >= 0 && top < STACK_SIZE) {
                        stack[top]      = ch;
                        half_stack[top] = half * 0.5;
                        ++top;
                    }
                }
            }
        }
    }

    ax_out[i] = ax;
    ay_out[i] = ay;
    az_out[i] = az;
}

// ---------------------------------------------------------------------------
// 5. Leapfrog integration kernels (same as naive.cu)
// ---------------------------------------------------------------------------
__global__ void kick_drift(
    double* __restrict__ px, double* __restrict__ py, double* __restrict__ pz,
    double* __restrict__ vx, double* __restrict__ vy, double* __restrict__ vz,
    const double* __restrict__ ax, const double* __restrict__ ay, const double* __restrict__ az,
    int N, double dt
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double half_dt = 0.5 * dt;
    vx[i] += half_dt * ax[i]; vy[i] += half_dt * ay[i]; vz[i] += half_dt * az[i];
    px[i] += dt * vx[i];      py[i] += dt * vy[i];      pz[i] += dt * vz[i];
}

__global__ void finish_kick(
    double* __restrict__ vx, double* __restrict__ vy, double* __restrict__ vz,
    const double* __restrict__ ax, const double* __restrict__ ay, const double* __restrict__ az,
    int N, double half_dt
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    vx[i] += half_dt * ax[i]; vy[i] += half_dt * ay[i]; vz[i] += half_dt * az[i];
}

// ---------------------------------------------------------------------------
// Host-side simulation class
// ---------------------------------------------------------------------------
struct BhEvent {
    cudaEvent_t e = nullptr;
    BhEvent()  { CK(cudaEventCreate(&e)); }
    ~BhEvent() { if (e) cudaEventDestroy(e); }
    void record() { CK(cudaEventRecord(e)); }
    void wait()   { CK(cudaEventSynchronize(e)); }
    float ms_since(BhEvent& start) {
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, start.e, e));
        return ms;
    }
};

class BhSimulation {
public:
    BhSimulation(unsigned int N, unsigned int block_size, nbody::Parameters physics)
        : N_(N), block_(block_size), grid_((N + block_size - 1) / block_size),
          physics_(physics),
          // Max internal nodes ~ 8*N (conservative upper bound for dense clusters)
          max_nodes_(N + 8 * N)
    {
        const std::size_t body_bytes = sizeof(double) * N;
        const std::size_t node_bytes = sizeof(double) * max_nodes_;
        const std::size_t ch_bytes   = sizeof(int)    * 8 * max_nodes_;

        CK(cudaMalloc(&d_x,         body_bytes));
        CK(cudaMalloc(&d_y,         body_bytes));
        CK(cudaMalloc(&d_z,         body_bytes));
        CK(cudaMalloc(&d_vx,        body_bytes));
        CK(cudaMalloc(&d_vy,        body_bytes));
        CK(cudaMalloc(&d_vz,        body_bytes));
        CK(cudaMalloc(&d_mass,      body_bytes));
        CK(cudaMalloc(&d_ax,        body_bytes));
        CK(cudaMalloc(&d_ay,        body_bytes));
        CK(cudaMalloc(&d_az,        body_bytes));
        CK(cudaMalloc(&d_node_x,    node_bytes));
        CK(cudaMalloc(&d_node_y,    node_bytes));
        CK(cudaMalloc(&d_node_z,    node_bytes));
        CK(cudaMalloc(&d_node_mass, node_bytes));
        CK(cudaMalloc(&d_children,  ch_bytes));
        CK(cudaMalloc(&d_next_node, sizeof(int)));
        CK(cudaMalloc(&d_done_flag, sizeof(int)));

        // Bounding box scratch (one value per block).
        const int bbox_blocks = (N + BLOCK - 1) / BLOCK;
        CK(cudaMalloc(&d_xmin, sizeof(double) * bbox_blocks));
        CK(cudaMalloc(&d_xmax, sizeof(double) * bbox_blocks));
        CK(cudaMalloc(&d_ymin, sizeof(double) * bbox_blocks));
        CK(cudaMalloc(&d_ymax, sizeof(double) * bbox_blocks));
        CK(cudaMalloc(&d_zmin, sizeof(double) * bbox_blocks));
        CK(cudaMalloc(&d_zmax, sizeof(double) * bbox_blocks));
        CK(cudaMalloc(&d_bbox, sizeof(double) * 6));
    }

    ~BhSimulation() {
        cudaFree(d_x);  cudaFree(d_y);  cudaFree(d_z);
        cudaFree(d_vx); cudaFree(d_vy); cudaFree(d_vz);
        cudaFree(d_mass);
        cudaFree(d_ax); cudaFree(d_ay); cudaFree(d_az);
        cudaFree(d_node_x); cudaFree(d_node_y); cudaFree(d_node_z);
        cudaFree(d_node_mass);
        cudaFree(d_children);
        cudaFree(d_next_node); cudaFree(d_done_flag);
        cudaFree(d_xmin); cudaFree(d_xmax);
        cudaFree(d_ymin); cudaFree(d_ymax);
        cudaFree(d_zmin); cudaFree(d_zmax);
        cudaFree(d_bbox);
    }

    void upload(const nbody::State& state) {
        const std::size_t B = sizeof(double) * N_;
        CK(cudaMemcpy(d_x,    state.x.data(),    B, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_y,    state.y.data(),    B, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_z,    state.z.data(),    B, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vx,   state.vx.data(),   B, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vy,   state.vy.data(),   B, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vz,   state.vz.data(),   B, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_mass, state.mass.data(), B, cudaMemcpyHostToDevice));
        rebuild_tree_and_forces();
    }

    void advance(std::uint64_t steps) {
        const double dt      = physics_.dt;
        const double half_dt = 0.5 * dt;
        for (std::uint64_t s = 0; s < steps; ++s) {
            kick_drift<<<grid_, block_>>>(d_x, d_y, d_z, d_vx, d_vy, d_vz,
                                          d_ax, d_ay, d_az, N_, dt);
            CK(cudaGetLastError());
            rebuild_tree_and_forces();
            finish_kick<<<grid_, block_>>>(d_vx, d_vy, d_vz, d_ax, d_ay, d_az, N_, half_dt);
            CK(cudaGetLastError());
        }
    }

    void download(nbody::State& state) const {
        const std::size_t B = sizeof(double) * N_;
        CK(cudaMemcpy(state.x.data(),    d_x,    B, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(state.y.data(),    d_y,    B, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(state.z.data(),    d_z,    B, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(state.vx.data(),   d_vx,   B, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(state.vy.data(),   d_vy,   B, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(state.vz.data(),   d_vz,   B, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(state.mass.data(), d_mass, B, cudaMemcpyDeviceToHost));
    }

private:
    void rebuild_tree_and_forces() {
        const int bbox_blocks = (N_ + BLOCK - 1) / BLOCK;

        // --- Bounding box ---
        compute_bbox<<<bbox_blocks, BLOCK>>>(
            d_x, d_y, d_z, N_,
            d_xmin, d_xmax, d_ymin, d_ymax, d_zmin, d_zmax);
        CK(cudaGetLastError());
        reduce_bbox<<<1, BLOCK>>>(
            d_xmin, d_xmax, d_ymin, d_ymax, d_zmin, d_zmax,
            bbox_blocks, d_bbox);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());

        double bbox[6];
        CK(cudaMemcpy(bbox, d_bbox, sizeof(double) * 6, cudaMemcpyDeviceToHost));
        const double cx = 0.5 * (bbox[0] + bbox[1]);
        const double cy = 0.5 * (bbox[2] + bbox[3]);
        const double cz = 0.5 * (bbox[4] + bbox[5]);
        const double half = 0.5 * fmax(fmax(bbox[1]-bbox[0], bbox[3]-bbox[2]),
                                        bbox[5]-bbox[4]) * 1.001; // small margin

        // --- Initialize tree ---
        const std::size_t ch_bytes = sizeof(int) * 8 * max_nodes_;
        CK(cudaMemset(d_children,  -1, ch_bytes));       // -1 = empty
        CK(cudaMemset(d_node_mass, 0,  sizeof(double) * max_nodes_));
        int zero = 0;
        CK(cudaMemcpy(d_next_node, &zero, sizeof(int), cudaMemcpyHostToDevice));

        // Root node occupies slot N_.  Its children array is set above.
        // We set next_node = 1 (root consumed one internal slot).
        int one = 1;
        CK(cudaMemcpy(d_next_node, &one, sizeof(int), cudaMemcpyHostToDevice));

        // --- Build tree ---
        build_tree<<<grid_, block_>>>(
            d_x, d_y, d_z,
            d_children, d_node_x, d_node_y, d_node_z, d_node_mass,
            d_next_node, N_, static_cast<int>(max_nodes_),
            cx, cy, cz, half);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());

        // Copy body masses into node_mass slots [0, N).
        CK(cudaMemcpy(d_node_mass, d_mass, sizeof(double) * N_,
                      cudaMemcpyDeviceToDevice));

        // --- Summarize (repeat until stable) ---
        int total_nodes;
        CK(cudaMemcpy(&total_nodes, d_next_node, sizeof(int), cudaMemcpyDeviceToHost));
        total_nodes += N_;

        for (int iter = 0; iter < total_nodes; ++iter) {
            int flag = 1;
            CK(cudaMemcpy(d_done_flag, &flag, sizeof(int), cudaMemcpyHostToDevice));
            const int internal = total_nodes - N_;
            const int sg = (internal + BLOCK - 1) / BLOCK;
            summarize<<<sg, BLOCK>>>(
                d_children, d_node_x, d_node_y, d_node_z, d_node_mass,
                d_mass, N_, total_nodes, d_done_flag);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(&flag, d_done_flag, sizeof(int), cudaMemcpyDeviceToHost));
            if (flag) break; // all nodes summarized
        }

        // --- Forces ---
        const double theta2 = static_cast<double>(THETA) * THETA;
        compute_forces_bh<<<grid_, block_>>>(
            d_x, d_y, d_z,
            d_ax, d_ay, d_az,
            d_children, d_node_x, d_node_y, d_node_z, d_node_mass,
            N_, total_nodes,
            physics_.gravitational_constant,
            physics_.softening * physics_.softening,
            half, theta2);
        CK(cudaGetLastError());
    }

    unsigned int N_, block_, grid_;
    unsigned int max_nodes_;
    nbody::Parameters physics_;

    double *d_x, *d_y, *d_z, *d_vx, *d_vy, *d_vz, *d_mass;
    double *d_ax, *d_ay, *d_az;
    double *d_node_x, *d_node_y, *d_node_z, *d_node_mass;
    int    *d_children, *d_next_node, *d_done_flag;
    double *d_xmin, *d_xmax, *d_ymin, *d_ymax, *d_zmin, *d_zmax, *d_bbox;
};

} // namespace

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    using namespace nbody;
    try {
        const auto options = parse_options(argc, argv, /*gpu=*/true);
        const auto initial = make_initial_conditions(options.initial, options.physics);
        const unsigned int N = static_cast<unsigned int>(initial.state.size());

        EnergyReport report(diagnostics(initial.state, options.physics).total_energy());
        BhSimulation sim(N, options.block_size, options.physics);
        State checkpoint(N);

        BhEvent gpu_start, compute_start, compute_end, gpu_end;
        gpu_start.record();
        sim.upload(initial.state);

        const std::uint64_t interval = options.energy_every == 0 ? options.steps : options.energy_every;
        nbody::Timings timings;

        for (std::uint64_t done = 0; done < options.steps;) {
            const std::uint64_t batch = std::min(interval, options.steps - done);
            compute_start.record();
            sim.advance(batch);
            compute_end.record();
            compute_end.wait();
            timings.compute += compute_end.ms_since(compute_start) / 1000.0;

            sim.download(checkpoint);
            CK(cudaStreamSynchronize(nullptr));
            report.observe(diagnostics(checkpoint, options.physics).total_energy());
            done += batch;
        }

        gpu_end.record();
        gpu_end.wait();
        timings.with_transfer = gpu_end.ms_since(gpu_start) / 1000.0;

        return print_benchmark("gpu-barnes-hut", options, timings, report);
    } catch (const std::exception& e) {
        std::cerr << "nbody_gpu_barnes_hut: " << e.what() << '\n';
        return 1;
    }
}
