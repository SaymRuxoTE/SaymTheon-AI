SAYMTHEON CPU OPTIMIZATION V3 — AVX2 + ARM NEON
================================================

Bu paket, yüklediğin main.cpp, compute_backend.cpp, compute_backend.hpp,
types.hpp ve build.bat dosyaları temel alınarak hazırlanmıştır.

İçerik:
- Varsayılan context sınırı 64'ten 128'e çıkarıldı.
- --max-tokens N artık kesin yeni-token üst sınırı olarak uygulanıyor.
- Otomatik üretim, EOS gelmezse context sınırına kadar uzayabilir.
- Benchmark sırasında her token'da stdout flush edilmediği için terminal I/O
  maliyetinin decode TPS ölçümünü kirletmesi azaltıldı.
- Q2_K/Q3_K/Q6_K dequantization sonrasındaki 256 elemanlık dot product,
  x86 AVX2/FMA veya ARM NEON vektör indirgemesi kullanır; scalar fallback korundu.
- --inspect çıktısına GGUF tensor quantization türü envanteri eklendi.
- run_long_reply_test.bat ve run_benchmark.bat eklendi.

Kurulum:
1. Önce mevcut proje klasörünü yedekle.
2. ZIP içindeki src klasörünü proje kökündeki src ile birleştir/değiştir.
3. build.bat dosyasını proje kökünde çalıştır.
4. run_long_reply_test.bat ile cevap uzunluğunu kontrol et.
5. run_benchmark.bat ile prefill/decode TPS ölç.

Notlar:
- --ctx 256, KV cache'i 128 context'e göre yaklaşık iki kat, eski 64 context'e
  göre yaklaşık dört kat büyütür. Daha az bellek için --ctx 64 kullan.
- --max-tokens 128 bir üst sınırdır; model EOS üretirse daha erken biter.
- Kernel optimizasyonu yerel derlemede g++ ile derleme kontrolünden geçti; gerçek
  TPS kazancı hedef bilgisayarda benchmark ile ölçülmelidir.
- Q4_K_M desteği bu pakette etkinleştirilmedi. Q4_K_M, tek bir tensor türü değil,
  çoğunlukla Q4_K ve bazı tensorlarda Q5_K/Q6_K gibi türler içerebilen karma
  bir GGUF quantization adıdır. Eksiksiz destek için hedef Q4_K_M GGUF içindeki
  tensor türleri envanteri ve her türün yükleme/embedding/matmul yolları gerekir.
  Q4_K_M modelini --inspect ile açıp [GGUF-TYPES] satırlarını gönderirsen, destek
  kapsamını dosyanın gerçek tür dağılımına göre tamamlayabiliriz.
  Bilinmeyen türleri yalnızca kabul etmek, doğru inference anlamına gelmez.


CPU PARALLELISM (V2)
-------------------
V2 enables OpenMP row-parallel execution for Q8_0, Q2_K, Q3_K and Q6_K matrix-vector kernels. Build now uses -fopenmp. The benchmark script starts with OMP_NUM_THREADS=6, matching a 6-core CPU as a conservative baseline. Compare 6 versus 12 threads by changing OMP_NUM_THREADS in run_benchmark.bat; more threads are not guaranteed to be faster.

Expected result: unknown until benchmarked on your exact machine/model. Please compare old and new build with the same GGUF, prompt, --ctx, and --max-tokens. Do not infer a speedup from compilation alone. If the executable reports a missing libgomp DLL, keep C:\winlibs\mingw64\bin in PATH as the batch scripts do.


ARM NEON (V3)
-------------
- Q2_K/Q3_K/Q6_K 256-float dot-product reduction için ARM NEON yolu eklendi.
- Q8_0 ve RMSNorm dosyada zaten bulunan NEON yollarını kullanmaya devam eder.
- ARM build açılışta [CPU] ARM NEON yazdırır; x86 AVX2/FMA ve scalar fallback korunur.
- ARM64 Linux için build_arm64.sh eklendi. Bu script için AArch64 GCC toolchain/sysroot gerekir; yerel ARM64 Linux'ta CXX=g++ ile kullanılabilir.
- Windows build.bat hâlâ x86 WinLibs hedeflidir ve ARM toolchain değildir.
- NEON 128-bit vektörde 4 adet FP32 lane işler. 8x toplam hız artışı garanti değildir; dequantization Q2_K/Q3_K/Q6_K tarafında hâlâ scalar durumdadır.
- NEON dalı bu ortamda ARM toolchain/sysroot bulunmadığından hedef ARM cihazda çalıştırılarak doğrulanmadı. x86 build'in derlenmesi ARM doğrulaması yerine geçmez.
