/* Nhom CE340.R11 – ghep chuoi ky tu va go dau tieng Viet kieu Telex.
 *
 * Tu dang go duoc luu duoi dang day phim tho (vd "CHAOF"); moi lan hien thi thi
 * dung lai tu dau theo quy tac Telex (vd "CHÀO"). Nho vay XOA chi can bo phim cuoi.
 *   AA EE OO -> Â Ê Ô     AW OW UW -> Ă Ơ Ư (UOW -> ƯƠ)     DD -> Đ
 *   S F R X 5 -> sac huyen hoi nga nang (so 5 thay J vi J la ky hieu dong)
 *   Bam lai cung dau -> bo dau va giu chu cai (vd "ASS" -> "AS").
 * Dat dau theo kieu cu: nguyen am co mu/moc > 3 nguyen am: giua >
 * 2 nguyen am: co phu am cuoi thi am thu hai, khong thi am thu nhat (HÒA, MÙA, TOÁN).
 */
#include "app_text.h"
#include <string.h>

#define MAX_TEXT 384      // byte UTF-8 cua chuoi da chot
#define MAX_KEYS 24       // so phim toi da cua 1 tu

enum { MOD_NONE = 0, MOD_CIRC, MOD_BREVE, MOD_HORN, MOD_STROKE };

typedef struct { char base; unsigned char mod; } unit_t;

static char s_text[MAX_TEXT];
static char s_keys[MAX_KEYS + 1];
static int s_nkeys = 0;
static text_mode_t s_mode = TEXT_MODE_VI;

/* hang: A Ă Â E Ê I O Ô Ơ U Ư Y ; cot: khong dau, sac, huyen, hoi, nga, nang */
static const char *const VOWEL[12][6] = {
  {"A", "Á", "À", "Ả", "Ã", "Ạ"}, {"Ă", "Ắ", "Ằ", "Ẳ", "Ẵ", "Ặ"}, {"Â", "Ấ", "Ầ", "Ẩ", "Ẫ", "Ậ"},
  {"E", "É", "È", "Ẻ", "Ẽ", "Ẹ"}, {"Ê", "Ế", "Ề", "Ể", "Ễ", "Ệ"}, {"I", "Í", "Ì", "Ỉ", "Ĩ", "Ị"},
  {"O", "Ó", "Ò", "Ỏ", "Õ", "Ọ"}, {"Ô", "Ố", "Ồ", "Ổ", "Ỗ", "Ộ"}, {"Ơ", "Ớ", "Ờ", "Ở", "Ỡ", "Ợ"},
  {"U", "Ú", "Ù", "Ủ", "Ũ", "Ụ"}, {"Ư", "Ứ", "Ừ", "Ử", "Ữ", "Ự"}, {"Y", "Ý", "Ỳ", "Ỷ", "Ỹ", "Ỵ"},
};

static int is_vowel(char c) { return c == 'A' || c == 'E' || c == 'I' || c == 'O' || c == 'U' || c == 'Y'; }

static int tone_of(char k) {
  switch (k) { case 'S': return 1; case 'F': return 2; case 'R': return 3; case 'X': return 4; case '5': case 'J': return 5; }
  return 0;
}

static int vowel_row(unit_t u) {
  switch (u.base) {
    case 'A': return u.mod == MOD_BREVE ? 1 : (u.mod == MOD_CIRC ? 2 : 0);
    case 'E': return u.mod == MOD_CIRC ? 4 : 3;
    case 'I': return 5;
    case 'O': return u.mod == MOD_CIRC ? 7 : (u.mod == MOD_HORN ? 8 : 6);
    case 'U': return u.mod == MOD_HORN ? 10 : 9;
    case 'Y': return 11;
  }
  return -1;
}

/* Vi tri cac nguyen am cua tu (bo U sau Q va I sau G khi theo sau la nguyen am) */
static int vowel_idx(const unit_t *u, int n, int *idx) {
  int m = 0;
  for (int i = 0; i < n; i++) {
    if (!is_vowel(u[i].base)) continue;
    if (i > 0 && u[i].base == 'U' && u[i - 1].base == 'Q') continue;
    if (i > 0 && u[i].base == 'I' && u[i - 1].base == 'G' && i + 1 < n && is_vowel(u[i + 1].base)) continue;
    idx[m++] = i;
  }
  return m;
}

static int has_vowel(const unit_t *u, int n) { int idx[MAX_KEYS]; return vowel_idx(u, n, idx) > 0; }

/* Dung tu Telex tu day phim; tra ve so unit, tone dat vao *tone */
static int build(const char *keys, int nk, unit_t *u, int *tone) {
  int n = 0;
  *tone = 0;
  for (int i = 0; i < nk; i++) {
    char k = keys[i];
    int t = tone_of(k);
    if (t && has_vowel(u, n)) {
      if (t == *tone) {                     // bam lai cung dau: bo dau, giu chu
        *tone = 0;
        if (k != '5' && n < MAX_KEYS) { u[n].base = k; u[n].mod = MOD_NONE; n++; }
      } else {
        *tone = t;
      }
      continue;
    }
    if (k == '5') continue;                  // 5 chi co nghia la dau nang
    if (k == 'W') {
      int idx[MAX_KEYS], m = vowel_idx(u, n, idx), done = 0;
      for (int j = m - 1; j > 0 && !done; j--)            // UO -> ƯƠ
        if (u[idx[j - 1]].base == 'U' && u[idx[j]].base == 'O' && idx[j] == idx[j - 1] + 1 &&
            u[idx[j - 1]].mod == MOD_NONE && u[idx[j]].mod == MOD_NONE) {
          u[idx[j - 1]].mod = MOD_HORN; u[idx[j]].mod = MOD_HORN; done = 1;
        }
      for (int j = m - 1; j >= 0 && !done; j--) {
        unit_t *v = &u[idx[j]];
        if (v->mod != MOD_NONE) { done = 2; break; }       // da co mu/moc: bo qua W thua
        if (v->base == 'A') { v->mod = MOD_BREVE; done = 1; }
        else if (v->base == 'O' || v->base == 'U') { v->mod = MOD_HORN; done = 1; }
      }
      if (!done && n < MAX_KEYS) { u[n].base = 'U'; u[n].mod = MOD_HORN; n++; }   // W dung rieng -> Ư
      continue;
    }
    if ((k == 'A' || k == 'E' || k == 'O') && n > 0 && u[n - 1].base == k && u[n - 1].mod == MOD_NONE) {
      u[n - 1].mod = MOD_CIRC; continue;
    }
    if (k == 'D' && n > 0 && u[n - 1].base == 'D' && u[n - 1].mod == MOD_NONE) {
      u[n - 1].mod = MOD_STROKE; continue;
    }
    if (n < MAX_KEYS) { u[n].base = k; u[n].mod = MOD_NONE; n++; }
  }
  return n;
}

static int tone_pos(const unit_t *u, int n) {
  int idx[MAX_KEYS], m = vowel_idx(u, n, idx);
  if (m == 0) return -1;
  int pos = -1;
  for (int j = 0; j < m; j++)
    if (u[idx[j]].mod == MOD_CIRC || u[idx[j]].mod == MOD_BREVE || u[idx[j]].mod == MOD_HORN) pos = idx[j];
  if (pos >= 0) return pos;
  if (m == 1) return idx[0];
  if (m >= 3) return idx[1];
  return (idx[1] + 1 < n) ? idx[1] : idx[0];   // co phu am cuoi -> am thu hai
}

static void append(char *out, size_t n, const char *s) {
  size_t a = strlen(out), b = strlen(s);
  if (a + b + 1 > n) return;
  memcpy(out + a, s, b + 1);
}

static void render_word(char *out, size_t n) {
  out[0] = 0;
  if (s_mode != TEXT_MODE_VI) {               // Anh, So: giu nguyen phim
    for (int i = 0; i < s_nkeys; i++) { char c[2] = {s_keys[i], 0}; append(out, n, c); }
    return;
  }
  unit_t u[MAX_KEYS];
  int tone, nu = build(s_keys, s_nkeys, u, &tone);
  int tp = tone ? tone_pos(u, nu) : -1;
  for (int i = 0; i < nu; i++) {
    int row = vowel_row(u[i]);
    if (row >= 0) append(out, n, VOWEL[row][i == tp ? tone : 0]);
    else if (u[i].base == 'D' && u[i].mod == MOD_STROKE) append(out, n, "Đ");
    else { char c[2] = {u[i].base, 0}; append(out, n, c); }
  }
}

static void commit_word(void) {
  char w[MAX_KEYS * 4 + 1];
  render_word(w, sizeof(w));
  size_t need = strlen(w);
  while (strlen(s_text) + need + 2 > MAX_TEXT) {   // day: bo tu dau chuoi
    char *sp = strchr(s_text, ' ');
    if (!sp) { s_text[0] = 0; break; }
    memmove(s_text, sp + 1, strlen(sp + 1) + 1);
  }
  append(s_text, MAX_TEXT, w);
  s_nkeys = 0; s_keys[0] = 0;
}

void text_reset(void) { s_text[0] = 0; s_nkeys = 0; s_keys[0] = 0; }

void text_set_mode(text_mode_t m) {
  if (s_nkeys) { commit_word(); append(s_text, MAX_TEXT, " "); }
  s_mode = m;
}

text_mode_t text_get_mode(void) { return s_mode; }

const char *text_mode_name(text_mode_t m) {
  switch (m) {
    case TEXT_MODE_EN: return "CHU ANH";
    case TEXT_MODE_VI: return "CHU VIET (TELEX)";
    case TEXT_MODE_NUM: return "SO";
    default: return "?";
  }
}

void text_key(char k) {
  if (s_nkeys >= MAX_KEYS) { commit_word(); }
  s_keys[s_nkeys++] = k; s_keys[s_nkeys] = 0;
}

void text_space(void) {
  if (s_nkeys) commit_word();
  size_t l = strlen(s_text);
  if (l && s_text[l - 1] != ' ') append(s_text, MAX_TEXT, " ");
}

void text_confirm(char *word_out, size_t n) {
  if (word_out && n) render_word(word_out, n);
  text_space();
}

void text_delete(void) {
  if (s_nkeys) { s_keys[--s_nkeys] = 0; return; }
  size_t l = strlen(s_text);
  if (!l) return;
  l--;                                               // lui ve dau ky tu UTF-8 cuoi
  while (l > 0 && ((unsigned char)s_text[l] & 0xC0) == 0x80) l--;
  s_text[l] = 0;
}

const char *text_committed(void) { return s_text; }

void text_current_word(char *out, size_t n) { render_word(out, n); }
