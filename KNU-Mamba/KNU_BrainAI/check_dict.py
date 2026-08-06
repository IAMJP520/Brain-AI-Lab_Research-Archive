import sys
import os

# 현재 경로 설정을 위해 (필요시 경로 수정)
sys.path.insert(0, os.getcwd())

try:
    from libero.libero import benchmark
    
    # 벤치마크 딕셔너리 가져오기
    bench_dict = benchmark.get_benchmark_dict()
    
    print(f"\n{'='*10} 등록된 벤치마크 목록 (총 {len(bench_dict)}개) {'='*10}")
    
    # 리스트 출력
    keys = sorted(list(bench_dict.keys()))
    for key in keys:
        print(f"- {key}")
        
    print(f"{'='*40}\n")

    # 우리가 쓰려는 이름이 있는지 확인
    target = "libero_object_temp_x0.1"
    if target in bench_dict:
        print(f"✅ '{target}'이(가) 리스트에 있습니다!")
    else:
        print(f"❌ '{target}'은(는) 리스트에 없습니다. (이래서 KeyError 발생)")

except ImportError:
    print("libero 라이브러리를 찾을 수 없습니다. 실행 경로를 확인해주세요.")
except Exception as e:
    print(f"에러 발생: {e}")