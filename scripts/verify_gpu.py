"""
GPU Verification Script for PyTorch CUDA Setup
===============================================
This script verifies that CUDA is properly installed and working with PyTorch.
Run this after installing PyTorch with CUDA support.
"""

import torch
import time
import sys


def print_section(title):
    """Print a formatted section header"""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def check_cuda_availability():
    """Check if CUDA is available"""
    print_section("1. CUDA Availability Check")
    
    cuda_available = torch.cuda.is_available()
    print(f"✓ CUDA Available: {cuda_available}")
    
    if not cuda_available:
        print("\n❌ CUDA is NOT available!")
        print("\nPossible reasons:")
        print("  1. PyTorch CPU-only version is installed")
        print("  2. NVIDIA drivers are not installed")
        print("  3. No NVIDIA GPU in the system")
        print("\nTo install CUDA-enabled PyTorch:")
        print("  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
        return False
    
    return True


def print_gpu_info():
    """Print detailed GPU information"""
    print_section("2. GPU Information")
    
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"cuDNN Version: {torch.backends.cudnn.version()}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    
    for i in range(torch.cuda.device_count()):
        print(f"\n--- GPU {i} ---")
        print(f"Name: {torch.cuda.get_device_name(i)}")
        print(f"Compute Capability: {torch.cuda.get_device_capability(i)}")
        
        # Get memory info
        total_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)  # GB
        print(f"Total Memory: {total_memory:.2f} GB")
        
        # Current memory usage
        allocated = torch.cuda.memory_allocated(i) / (1024**3)
        reserved = torch.cuda.memory_reserved(i) / (1024**3)
        print(f"Currently Allocated: {allocated:.2f} GB")
        print(f"Currently Reserved: {reserved:.2f} GB")


def test_gpu_tensor_operations():
    """Test basic GPU tensor operations"""
    print_section("3. GPU Tensor Operations Test")
    
    try:
        # Create tensors on GPU
        print("Creating tensors on GPU...")
        x = torch.randn(1000, 1000, device='cuda')
        y = torch.randn(1000, 1000, device='cuda')
        
        print(f"✓ Tensor x shape: {x.shape}, device: {x.device}")
        print(f"✓ Tensor y shape: {y.shape}, device: {y.device}")
        
        # Perform operations
        print("\nPerforming matrix multiplication on GPU...")
        z = torch.matmul(x, y)
        print(f"✓ Result shape: {z.shape}, device: {z.device}")
        
        # Move to CPU
        z_cpu = z.cpu()
        print(f"✓ Moved to CPU: {z_cpu.device}")
        
        print("\n✅ GPU tensor operations successful!")
        return True
        
    except Exception as e:
        print(f"\n❌ GPU tensor operations failed: {e}")
        return False


def benchmark_gpu_vs_cpu():
    """Benchmark GPU vs CPU performance"""
    print_section("4. GPU vs CPU Performance Benchmark")
    
    size = 5000
    iterations = 10
    
    print(f"Matrix size: {size}x{size}")
    print(f"Iterations: {iterations}")
    
    # CPU benchmark
    print("\n--- CPU Benchmark ---")
    x_cpu = torch.randn(size, size)
    y_cpu = torch.randn(size, size)
    
    start = time.time()
    for _ in range(iterations):
        z_cpu = torch.matmul(x_cpu, y_cpu)
    cpu_time = time.time() - start
    print(f"CPU Time: {cpu_time:.3f} seconds")
    
    # GPU benchmark
    print("\n--- GPU Benchmark ---")
    x_gpu = torch.randn(size, size, device='cuda')
    y_gpu = torch.randn(size, size, device='cuda')
    
    # Warm-up
    for _ in range(3):
        _ = torch.matmul(x_gpu, y_gpu)
    torch.cuda.synchronize()
    
    start = time.time()
    for _ in range(iterations):
        z_gpu = torch.matmul(x_gpu, y_gpu)
    torch.cuda.synchronize()
    gpu_time = time.time() - start
    print(f"GPU Time: {gpu_time:.3f} seconds")
    
    # Speedup
    speedup = cpu_time / gpu_time
    print(f"\n🚀 GPU Speedup: {speedup:.2f}x faster than CPU")
    
    if speedup > 1.5:
        print("✅ GPU is significantly faster!")
        return True
    else:
        print("⚠️  GPU speedup is lower than expected")
        return False


def test_mixed_precision():
    """Test mixed precision (AMP) support"""
    print_section("5. Mixed Precision (AMP) Test")
    
    try:
        print("Testing automatic mixed precision (AMP)...")
        
        # Create model and data
        model = torch.nn.Linear(100, 100).cuda()
        x = torch.randn(64, 100, device='cuda')
        
        # Test with autocast
        with torch.cuda.amp.autocast():
            output = model(x)
            print(f"✓ Output dtype with autocast: {output.dtype}")
        
        # Test GradScaler
        scaler = torch.cuda.amp.GradScaler()
        print(f"✓ GradScaler created successfully")
        
        print("\n✅ Mixed precision (AMP) is supported!")
        return True
        
    except Exception as e:
        print(f"\n❌ Mixed precision test failed: {e}")
        return False


def main():
    """Main verification function"""
    print("\n" + "="*70)
    print("  PyTorch CUDA GPU Verification Script")
    print("="*70)
    
    results = {}
    
    # 1. Check CUDA availability
    results['cuda_available'] = check_cuda_availability()
    if not results['cuda_available']:
        print("\n" + "="*70)
        print("  ❌ VERIFICATION FAILED: CUDA not available")
        print("="*70)
        sys.exit(1)
    
    # 2. Print GPU info
    print_gpu_info()
    
    # 3. Test GPU operations
    results['gpu_operations'] = test_gpu_tensor_operations()
    
    # 4. Benchmark GPU vs CPU
    results['gpu_faster'] = benchmark_gpu_vs_cpu()
    
    # 5. Test mixed precision
    results['amp_support'] = test_mixed_precision()
    
    # Final summary
    print_section("Verification Summary")
    
    all_passed = all(results.values())
    
    for test, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} - {test.replace('_', ' ').title()}")
    
    print("\n" + "="*70)
    if all_passed:
        print("  ✅ ALL TESTS PASSED - GPU is ready for training!")
    else:
        print("  ⚠️  SOME TESTS FAILED - Check errors above")
    print("="*70 + "\n")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
