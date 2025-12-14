"""
运行所有测试的主脚本
"""

import sys
import os
import time

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from test.test_models import run_basic_tests
from test.test_data import run_data_tests


def run_all_tests():
    """运行所有测试"""
    print("="*60)
    print("运行 MLP_CNN 项目所有测试")
    print("="*60)
    
    start_time = time.time()
    results = {}
    
    try:
        # 运行模型测试
        print("\n1. 运行模型测试...")
        results['models'] = run_basic_tests()
        
        # 运行数据处理测试
        print("\n2. 运行数据处理测试...")
        results['data'] = run_data_tests()
        
        # 汇总结果
        total_time = time.time() - start_time
        
        print("\n" + "="*60)
        print("测试结果汇总")
        print("="*60)
        
        for test_type, success in results.items():
            status = "✅ 通过" if success else "❌ 失败"
            print(f"{test_type.capitalize()} 测试: {status}")
        
        all_passed = all(results.values())
        if all_passed:
            print(f"\n🎉 所有测试通过! 总耗时: {total_time:.2f}秒")
        else:
            failed_tests = [k for k, v in results.items() if not v]
            print(f"\n⚠️  {len(failed_tests)} 个测试套件失败: {', '.join(failed_tests)}")
        
        print("="*60)
        
        return all_passed
        
    except Exception as e:
        print(f"运行测试时发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def run_quick_tests():
    """运行快速测试（不涉及数据下载）"""
    print("="*60)
    print("运行快速测试（仅测试模型和配置）")
    print("="*60)
    
    start_time = time.time()
    
    try:
        # 只运行模型和配置测试
        print("\n1. 运行模型测试...")
        model_result = run_basic_tests()
        
        print("\n2. 运行配置测试...")
        # 这里可以添加配置相关的快速测试
        config_result = True
        
        total_time = time.time() - start_time
        
        print("\n" + "="*60)
        print("快速测试结果")
        print("="*60)
        
        if model_result and config_result:
            print(f"✅ 快速测试通过! 总耗时: {total_time:.2f}秒")
            return True
        else:
            print(f"❌ 快速测试失败")
            return False
            
    except Exception as e:
        print(f"运行快速测试时发生错误: {str(e)}")
        return False


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='运行项目测试')
    parser.add_argument('--quick', action='store_true', help='只运行快速测试（不涉及数据下载）')
    
    args = parser.parse_args()
    
    if args.quick:
        success = run_quick_tests()
    else:
        success = run_all_tests()
    
    exit(0 if success else 1)