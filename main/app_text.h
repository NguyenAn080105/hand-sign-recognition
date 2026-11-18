/* Nhom CE340.R11 – ghep chuoi ky tu va go dau tieng Viet kieu Telex.
 * Thuan C, khong phu thuoc ESP-IDF (thu duoc tren may tinh).
 */
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  TEXT_MODE_EN = 0,   // chu tieng Anh: go thang chu cai
  TEXT_MODE_VI = 1,   // chu tieng Viet: Telex (S F R X = sac huyen hoi nga, so 5 = nang)
  TEXT_MODE_NUM = 2,  // so: go chu so
  TEXT_MODE_COUNT
} text_mode_t;

void text_reset(void);                 // xoa het chuoi
void text_set_mode(text_mode_t m);     // chot tu dang go roi doi che do
text_mode_t text_get_mode(void);
const char *text_mode_name(text_mode_t m);

void text_key(char k);                 // them 1 ky tu: 'A'..'Z', '0'..'9'
void text_space(void);                 // chot tu dang go + dau cach
void text_delete(void);                // xoa ky tu cuoi (trong tu dang go, neu rong thi trong chuoi da chot)
void text_confirm(char *word_out, size_t n);  // chot tu dang go + dau cach; tra ve tu vua chot (UTF-8)

// Chuoi da chot (UTF-8) va tu dang go (da ap dau Telex)
const char *text_committed(void);
void text_current_word(char *out, size_t n);

#ifdef __cplusplus
}
#endif
