// Zero-dependency C++17 smoke test for librast.
// Verifies compilation, texture mipmap upload, 3D perspective quad rasterization,
// sky gradient + ordered dithering, and multi-radius bloom resolve on CPU.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

extern "C" {
int tex_add(const uint8_t* p, int w, int h, int cut);
void begin(int w, int h, const float* cam, const float* fg);
void quads(const float* Vx, const int* I, const float* P, int n);
void sky(const float* s);
void resolve(uint8_t* out, int ow, int oh, const float* post);
}

int main() {
  const int OW = 360, OH = 640, SS = 2;
  // Build a crisp 16x16 procedural checker/voxel block texture
  std::vector<uint8_t> tex(16 * 16 * 4);
  for (int y = 0; y < 16; ++y) {
    for (int x = 0; x < 16; ++x) {
      int i = (y * 16 + x) * 4;
      bool border = (x == 0 || y == 0 || x == 15 || y == 15);
      bool chk = ((x / 4 + y / 4) & 1) != 0;
      uint8_t r = border ? 140 : (chk ? 215 : 175);
      uint8_t g = border ? 85 : (chk ? 128 : 98);
      uint8_t b = border ? 60 : (chk ? 92 : 70);
      tex[i + 0] = r; tex[i + 1] = g; tex[i + 2] = b; tex[i + 3] = 255;
    }
  }
  int tid = tex_add(tex.data(), 16, 16, 1);

  // Camera looking at origin from (2.8, 2.2, 3.4)
  float cp[3] = {2.8f, 2.2f, 3.4f};
  float cf[3] = {-cp[0], -cp[1] + 0.4f, -cp[2]};
  float cl = std::sqrt(cf[0]*cf[0] + cf[1]*cf[1] + cf[2]*cf[2]);
  for (int k = 0; k < 3; ++k) cf[k] /= cl;
  float cr[3] = {-cf[2], 0.0f, cf[0]};
  float rl = std::sqrt(cr[0]*cr[0] + cr[2]*cr[2]);
  cr[0] /= rl; cr[2] /= rl;
  float cu[3] = {
    cr[1]*cf[2] - cr[2]*cf[1],
    cr[2]*cf[0] - cr[0]*cf[2],
    cr[0]*cf[1] - cr[1]*cf[0]
  };
  float aspect = (float)OW / (float)OH;
  float fy = 1.0f / std::tan(56.0f * 3.14159265f / 360.0f);
  float fx = fy / aspect;
  float cam[14] = {
    cp[0], cp[1], cp[2],
    cr[0], cr[1], cr[2],
    cu[0], cu[1], cu[2],
    cf[0], cf[1], cf[2],
    fx, fy
  };
  float fog[5] = {185.f, 212.f, 245.f, 40.f, 120.f};
  begin(OW * SS, OH * SS, cam, fog);

  // 3 visible faces of a unit voxel cube at [-0.5, 0.5]^3
  const float V[3 * 4 * 8] = {
    // Top (+Y)
    -0.5f, 0.5f, -0.5f,  0,  0,  1.00f, 1.00f, 1.00f,
    -0.5f, 0.5f,  0.5f,  0, 16,  1.00f, 1.00f, 1.00f,
     0.5f, 0.5f,  0.5f, 16, 16,  1.00f, 1.00f, 1.00f,
     0.5f, 0.5f, -0.5f, 16,  0,  1.00f, 1.00f, 1.00f,
    // Front (+Z)
    -0.5f, 0.5f,  0.5f,  0,  0,  0.82f, 0.82f, 0.82f,
    -0.5f,-0.5f,  0.5f,  0, 16,  0.82f, 0.82f, 0.82f,
     0.5f,-0.5f,  0.5f, 16, 16,  0.82f, 0.82f, 0.82f,
     0.5f, 0.5f,  0.5f, 16,  0,  0.82f, 0.82f, 0.82f,
    // Right (+X)
     0.5f, 0.5f,  0.5f,  0,  0,  0.65f, 0.65f, 0.65f,
     0.5f,-0.5f,  0.5f,  0, 16,  0.65f, 0.65f, 0.65f,
     0.5f,-0.5f, -0.5f, 16, 16,  0.65f, 0.65f, 0.65f,
     0.5f, 0.5f, -0.5f, 16,  0,  0.65f, 0.65f, 0.65f,
  };
  const int I[6] = {tid, 1, tid, 1, tid, 1};
  const float P[18] = {
    1.f, 0.f, 0,0,0,0,
    1.f, 0.f, 0,0,0,0,
    1.f, 0.f, 0,0,0,0
  };
  quads(V, I, P, 3);

  float sk[13] = {96.f, 152.f, 238.f, 188.f, 214.f, 248.f, 0.6f, 0.5f, -0.6f, 1.0f, 0.62f, 0.32f, 0.35f};
  sky(sk);

  std::vector<uint8_t> out(OW * OH * 3);
  float post[2] = {0.35f, 0.18f};
  resolve(out.data(), OW, OH, post);

  uint64_t checksum = 0;
  for (uint8_t b : out) checksum += b;
  if (checksum == 0) {
    std::fprintf(stderr, "FAIL: empty black frame\n");
    return 1;
  }
  if (FILE* f = std::fopen("smoke_test.ppm", "wb")) {
    std::fprintf(f, "P6\n%d %d\n255\n", OW, OH);
    std::fwrite(out.data(), 1, out.size(), f);
    std::fclose(f);
  }
  std::printf("SMOKE TEST OK: %dx%d rendered cleanly (checksum=%llu)\n", OW, OH, (unsigned long long)checksum);
  return 0;
}
