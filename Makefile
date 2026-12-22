.PHONY: oracle selftest verify-cuda test coevo dispatch ablation clean

oracle:
	g++ -O3 -std=c++17 -Wall -Wextra -shared -fPIC kernels/cpu_oracle/cpu_oracle.cpp -o kernels/cpu_oracle/libcpu_oracle.so

selftest:
	g++ -O3 -std=c++17 -Wall -Wextra kernels/cpu_oracle/oracle_selftest.cpp kernels/cpu_oracle/cpu_oracle.cpp -o oracle_selftest
	./oracle_selftest
	rm -f oracle_selftest

verify-cuda:
	PYTHONPATH=src python3 scripts/verify_cuda_kernels.py

test: oracle
	PYTHONPATH=src python3 -m unittest discover -s tests -v

coevo: oracle
	PYTHONPATH=src python3 scripts/run_coevolution.py --rounds 5 --num-rows 40000 --gpu-profile a100

dispatch: oracle
	PYTHONPATH=src python3 scripts/train_dispatcher.py --samples 144 --gpu-profile a100

ablation: oracle
	PYTHONPATH=src python3 scripts/ablation_study.py --num-rows 25000 --gpu-profile a100

clean:
	rm -f kernels/cpu_oracle/libcpu_oracle.so oracle_selftest
	rm -rf build artifacts logs
