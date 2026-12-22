#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/PassPlugin.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

namespace {

// Static IR diagnostic pass inspecting GPU Group-By kernels for:
//   - atomic instruction density (contention risk under heavy hitters)
//   - conditional branch density (warp divergence risk)
//   - global vs shared memory load/store ratio (coalescing & privatization profile)
struct GroupByKernelAnalysisPass : public PassInfoMixin<GroupByKernelAnalysisPass> {
    PreservedAnalyses run(Function& F, FunctionAnalysisManager&) {
        if (F.isDeclaration()) {
            return PreservedAnalyses::all();
        }

        uint64_t total_insts = 0;
        uint64_t atomic_ops = 0;
        uint64_t cond_branches = 0;
        uint64_t global_mem_ops = 0;
        uint64_t shared_mem_ops = 0;

        for (BasicBlock& BB : F) {
            for (Instruction& I : BB) {
                ++total_insts;
                if (isa<AtomicRMWInst>(I) || isa<AtomicCmpXchgInst>(I)) {
                    ++atomic_ops;
                } else if (auto* BI = dyn_cast<BranchInst>(&I)) {
                    if (BI->isConditional()) {
                        ++cond_branches;
                    }
                } else if (auto* LI = dyn_cast<LoadInst>(&I)) {
                    unsigned as = LI->getPointerAddressSpace();
                    if (as == 3) {
                        ++shared_mem_ops;
                    } else {
                        ++global_mem_ops;
                    }
                } else if (auto* SI = dyn_cast<StoreInst>(&I)) {
                    unsigned as = SI->getPointerAddressSpace();
                    if (as == 3) {
                        ++shared_mem_ops;
                    } else {
                        ++global_mem_ops;
                    }
                }
            }
        }

        double atomic_density = total_insts ? (static_cast<double>(atomic_ops) / total_insts) : 0.0;
        double branch_density = total_insts ? (static_cast<double>(cond_branches) / total_insts) : 0.0;

        errs() << "{"kernel": "" << F.getName()
               << "", "instructions": " << total_insts
               << ", "atomic_ops": " << atomic_ops
               << ", "cond_branches": " << cond_branches
               << ", "global_mem_ops": " << global_mem_ops
               << ", "shared_mem_ops": " << shared_mem_ops
               << ", "atomic_density": " << atomic_density
               << ", "branch_density": " << branch_density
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
