#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/PassPlugin.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

namespace {

// Static LLVM IR diagnostic pass for NVPTX GPU Group-By kernels.
// Emits machine-readable JSON diagnostics consumed by the LLM Kernel Mutator:
//   - global vs shared atomic counts (heavy-hitter contention risk)
//   - conditional branch density & loop depth (warp divergence risk)
//   - global vs shared memory load/store profile (privatization & coalescing)
//   - warp-level shuffle/ballot intrinsic usage
struct GroupByKernelAnalysisPass : public PassInfoMixin<GroupByKernelAnalysisPass> {
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM) {
        if (F.isDeclaration()) {
            return PreservedAnalyses::all();
        }

        auto& LI = FAM.getResult<LoopAnalysis>(F);
        uint64_t total_insts = 0;
        uint64_t global_atomics = 0;
        uint64_t shared_atomics = 0;
        uint64_t cond_branches = 0;
        uint64_t global_mem_ops = 0;
        uint64_t shared_mem_ops = 0;
        uint64_t warp_intrinsics = 0;
        unsigned max_loop_depth = 0;

        for (BasicBlock& BB : F) {
            unsigned depth = LI.getLoopDepth(&BB);
            if (depth > max_loop_depth) {
                max_loop_depth = depth;
            }
            for (Instruction& I : BB) {
                ++total_insts;
                if (auto* RMW = dyn_cast<AtomicRMWInst>(&I)) {
                    if (RMW->getPointerAddressSpace() == 3) ++shared_atomics;
                    else ++global_atomics;
                } else if (auto* CAS = dyn_cast<AtomicCmpXchgInst>(&I)) {
                    if (CAS->getPointerAddressSpace() == 3) ++shared_atomics;
                    else ++global_atomics;
                } else if (auto* BI = dyn_cast<BranchInst>(&I)) {
                    if (BI->isConditional()) ++cond_branches;
                } else if (auto* LI_inst = dyn_cast<LoadInst>(&I)) {
                    if (LI_inst->getPointerAddressSpace() == 3) ++shared_mem_ops;
                    else ++global_mem_ops;
                } else if (auto* SI_inst = dyn_cast<StoreInst>(&I)) {
                    if (SI_inst->getPointerAddressSpace() == 3) ++shared_mem_ops;
                    else ++global_mem_ops;
                } else if (auto* CI = dyn_cast<CallBase>(&I)) {
                    if (Function* Callee = CI->getCalledFunction()) {
                        StringRef name = Callee->getName();
                        if (name.contains("shfl") || name.contains("ballot") || name.contains("match")) {
                            ++warp_intrinsics;
                        }
                    }
                }
            }
        }

        uint64_t total_atomics = global_atomics + shared_atomics;
        double atomic_density = total_insts ? (static_cast<double>(total_atomics) / total_insts) : 0.0;
        double branch_density = total_insts ? (static_cast<double>(cond_branches) / total_insts) : 0.0;
        double smem_ratio = (global_mem_ops + shared_mem_ops)
                                ? (static_cast<double>(shared_mem_ops) / (global_mem_ops + shared_mem_ops))
                                : 0.0;

        errs() << "{\"kernel\": \"" << F.getName()
               << "\", \"instructions\": " << total_insts
               << ", \"global_atomics\": " << global_atomics
               << ", \"shared_atomics\": " << shared_atomics
               << ", \"cond_branches\": " << cond_branches
               << ", \"global_mem_ops\": " << global_mem_ops
               << ", \"shared_mem_ops\": " << shared_mem_ops
               << ", \"warp_intrinsics\": " << warp_intrinsics
               << ", \"max_loop_depth\": " << max_loop_depth
               << ", \"atomic_density\": " << atomic_density
               << ", \"branch_density\": " << branch_density
               << ", \"smem_ratio\": " << smem_ratio
               << "}\n";

        return PreservedAnalyses::all();
    }
};

}  // namespace

extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo llvmGetPassPluginInfo() {
    return {
        LLVM_PLUGIN_API_VERSION,
        "GroupByKernelAnalysisPass",
        LLVM_VERSION_STRING,
        [](PassBuilder& PB) {
            PB.registerPipelineParsingCallback(
                [](StringRef Name, FunctionPassManager& FPM, ArrayRef<PassBuilder::PipelineElement>) {
                    if (Name == "groupby-kernel-analysis") {
                        FPM.addPass(GroupByKernelAnalysisPass());
                        return true;
                    }
                    return false;
                });
        }};
}
