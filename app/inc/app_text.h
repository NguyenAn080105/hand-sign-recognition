/* Text assembly and Vietnamese Telex input.
 * Plain C with no ESP-IDF dependency (can be tested on a PC).
 */
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  TEXT_MODE_EN = 0,   // English letters: typed as-is
  TEXT_MODE_VI = 1,   // Vietnamese letters: Telex (S F R X = acute grave hook tilde, digit 5 = dot-below)
  TEXT_MODE_NUM = 2,  // digits
  TEXT_MODE_COUNT
} text_mode_t;

void text_reset(void);                 // clear all text
void text_set_mode(text_mode_t m);     // commit the word being typed, then switch mode
text_mode_t text_get_mode(void);
const char *text_mode_name(text_mode_t m);

void text_key(char k);                 // append one key: 'A'..'Z', '0'..'9'
void text_space(void);                 // commit the word being typed and add a space
void text_delete(void);                // delete the last key of the word being typed, or the last committed character if it is empty
void text_confirm(char *word_out, size_t n);  // commit the word being typed and add a space; returns the committed word (UTF-8)

// Committed text (UTF-8) and the word being typed (Telex already applied)
const char *text_committed(void);
void text_current_word(char *out, size_t n);

#ifdef __cplusplus
}
#endif
