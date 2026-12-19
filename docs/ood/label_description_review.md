# Review of the LLM label descriptions (Member 3 → Member 4)

Scope: `LABEL_DESCRIPTIONS` in `src/llm/prompts.py` on `feature/llm-benchmark` (prompt v1), checked against
`data/processed/train.csv` and the broad-label notes in `docs/ood/annotation_policy.md`. Suggestions for prompt v2;
the descriptions not listed here look fine. Counts are train utterances that contain the keyword.

## Suggested description changes
| Label | v1 description | Suggested v2 description | Evidence in train |
|---|---|---|---|
| calendar_set | creating a calendar event or reminder | creating a calendar event, reminder or timer, including "remind me to call X" | 285 rows with `hatırlat`; `bana on dakikalık bir zamanlayıcı ayarlayabilir misin`; `sarah'ı ara` |
| email_query | checking or reading emails | checking or reading emails and messages | 17 rows with `mesaj`, e.g. `bana son mesajı söyle` |
| email_sendemail | writing or sending an email | writing or sending an email or message | 16 rows with `mesaj`, e.g. `jan a bir mesaj yaz ve de ki ben geç kalacağım` |
| email_querycontact | looking up a contact's email information | looking up a contact's details (phone number, email, address) | 27 rows with `telefon`, 13 with `adres` |
| email_addcontact | adding an email contact | adding or updating a contact | `telefon rehberimdeki annemin e-postasını değiştir` |
| iot_hue_lightchange | changing the colour of smart lights | changing the colour of smart lights or setting them to a specific brightness | `parlaklığı yüzde elliye ayarla`, `ışıkları yüzde yirmiye ayarla` |
| iot_wemo_on / iot_wemo_off | turning a smart plug or device on / off | turning a smart plug or a plugged-in appliance on / off (e.g. oven, washing machine, air conditioner) | `çamaşır makinesini başlat`, `fırını çalıştır`, `klimayı kapat` |
| music_likeness | saying one likes a song or artist | saying one likes a song or artist, or saving it to favourites | 30 rows with `kaydet`, 18 with `favori` |
| recommendation_locations | recommendations for places or restaurants | finding or recommending places, shops, restaurants or hotels, including where to buy something | 8 rows with `nereden`; `sushico'ya iki kişilik rezervasyon yapın` |
| social_post | posting on social media | posting on social media, including complaints sent to a company's account | 81 rows with `şikayet`, 43 with `müşteri` |
| transport_query | public transport and route information | directions, routes, travel times and train or bus schedules and fares | 13 rows with `yol tarifi`, 5 with `fiyat` |

## general_quirky and UNKNOWN (most important for the OOD run)
`general_quirky` (555 train rows) is mostly chit-chat and personal statements (`bugün harika bir akşam yemeği yedik`,
`nasıl hissediyorsun`), but it also contains a few help requests the assistant cannot perform
(`kodlama hatalarını ayıklama konusunda yardımcı olmanı istiyorum`). With "fits no other intent" in v1, an
UNKNOWN-enabled prompt gives the model two places for unsupported requests. Suggested v2 wording:

- general_quirky: "chit-chat, opinions, comments about one's day and questions about the assistant itself"
- UNKNOWN instruction (allow_unknown only): "Answer UNKNOWN when the user asks the assistant to perform a task or
  action that none of the intents covers, such as changing phone settings, paying, writing code or editing
  documents. Use general_quirky only for conversation, not for unsupported tasks."

This matches how the OOD pool is labelled: unsupported actions are near OOD, unrelated tasks are far OOD, and
chit-chat is ID (`general_quirky`). The team still has to confirm whether concrete code and maths requests count as
far OOD (Notes for the team, item 3 in `docs/workstreams/03-ood.md`).

## Invalid responses
See item 4 of the team notes: `status` invalid or error is a failure, never a rejection or an acceptance, and stays
in the denominator; UNKNOWN is a rejection; no AUROC for LLM decisions.
