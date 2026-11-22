# ЛИНЗА A/8 — что реально умеют 100–300M и 0,5–1B (первоисточники)

Метод: только чтение + веб, карточки моделей / tech report / лидерборды. Маркер `[ПРОВЕРЕНО]` = значение
видел в тексте страницы (URL указан); `[НЕ ПРОВЕРЕНО]` = источник закрыт гейтом/JS/картинкой.
Ограничение инструмента: страница обрезается ~8 КБ ⇒ таблицы в конце карточек и tech report не читались;
поэтому часть per-size чисел отсутствует — это пробел выборки, а не отсутствие чисел в источнике.

## 1. Размеры (факты архитектуры)

| Модель | total / active(non-emb) | прочее | Источник |
|---|---|---|---|
| Qwen3-0.6B | 0.6B / **0.44B** non-emb, 28 слоёв, GQA 16/8, 32768 ctx | thinking/non-thinking в одной модели | HF card Qwen/Qwen3-0.6B `[ПРОВЕРЕНО]` |
| Qwen2.5-0.5B | 0.49B / **0.36B** non-emb, 24 слоя, 14/2 | 32K ctx, Apache-2.0 | qwenlm.github.io/blog/qwen2.5-llm `[ПРОВЕРЕНО]` |
| Qwen2.5-1.5B | 1.54B / **1.31B** non-emb, 28 слоёв | 32K ctx | там же `[ПРОВЕРЕНО]` |
| Gemma-3-270M | 270M = **170M эмбеддинги + 100M блоки**, vocab 256k, 32K ctx, 6T токенов обучения | INT4 на Pixel 9 Pro: **0.75 % батареи за 25 диалогов** | developers.googleblog.com/en/introducing-gemma-3-270m `[ПРОВЕРЕНО]` |
| Llama-3.2-1B | **1.23B**, 128k ctx, до 9T токенов, дистилляция логитов 8B/70B | intended use: «agentic retrieval and summarization» | github meta-llama/llama-models models/llama3_2/MODEL_CARD.md `[ПРОВЕРЕНО]` |
| Phi-3-mini | 3.8B (3.3T токенов) — не «мини» по весу | MMLU 69 %, MT-Bench 8.38 | arXiv 2404.14219 abstract `[ПРОВЕРЕНО]` |
| SmolLM2 | 135M / 360M / 1.7B, ~11T токенов | 1.7B заявлен выше Qwen2.5-1.5B и Llama3.2-1B | arXiv 2502.02737 abstract `[ПРОВЕРЕНО]`; per-size числа `[НЕ ПРОВЕРЕНО]` |
| PromptGuard-2 | 22M / 86M, mDeBERTa-encoder, seq classification | метрики (AUC/recall@FPR) `[НЕ ПРОВЕРЕНО]` — карточка за лицензионным гейтом, llama.com отдаёт redirect-loop | PurpleLlama/Llama-Prompt-Guard-2/README `[ПРОВЕРЕНО: база mDeBERTa]` |

## 2. (а) JSON / структурный вывод

- Qwen2.5 как поколение заявляет «significant improvements … understanding structured data (e.g, tables),
  and generating structured outputs especially JSON» — это фича семейства, per-size метрики нет
  (qwenlm.github.io/blog/qwen2.5 + /qwen2.5-llm) `[ПРОВЕРЕНО]`.
- JSONSchemaBench (arXiv 2501.10868): 10K реальных JSON Schema, 6 движков constrained decoding —
  соответствие схеме даёт **внешний движок декодирования**, а не способность модели: «most uses guarantee
  constraint compliance given a schema». Значит валидная форма JSON у 100–300M достижима гарантированно;
  открытым остаётся содержательное заполнение полей `[ПРОВЕРЕНО abstract, чисел нет]`.
- Ни у одного вендора ≤300M нет опубликованного JSON/format-бенчмарка ⇒ на этом размере «умение JSON»
  = качество constrained decoding + fine-tune, а не измеренная способность.

## 3. (б) tool-call / function calling — где порог

- **BFCL, июль 2024:** xLAM-1b-fc-r (**1.35B**, deepseek-coder-1.3b base) — «the only tiny model with
  less than 2B parameters on the leaderboard», overall accuracy **78.94 %** (xLAM-7b-fc-r — 88.24 %).
  Формат вывода — JSON-only по жёсткому prompt-template. HF Salesforce/xLAM-1b-fc-r `[ПРОВЕРЕНО]`.
- **2025, <0.5B:** Hammer2.1 — семейство **0.5B / 1.5B / 3B / 7B** на Qwen2.5-Coder, «fine-tuned … function
  calling», оценено на **BFCL-v3**; июнь 2025 — интеграция 0.5B в Google AI Edge (on-device).
  Заявлено «best performance at comparable scales»; сами числа — таблицей-картинкой `[НЕ ПРОВЕРЕНО]`.
  HF MadeAgents/Hammer2.1-0.5b + github MadeAgents/Hammer `[ПРОВЕРЕНО: факт оценки и размеры]`.
- **MobileLLM (Meta, 125M/350M):** «+2.7 %/+4.3 % над SOTA 125M/350M» (layer-sharing вариант ещё +0.7/+0.8 %)
  и «demonstrates **close correctness to LLaMA-v2 7B in API calling tasks**» — то есть 350M после
  целенаправленного fine-tune догоняет 7B в узком API-calling, но это не general tool-use
  (arXiv 2402.14905 abstract) `[ПРОВЕРЕНО]`.
- **Деградация <0,5B:** «Small LLMs Are Weak Tool Learners» (arXiv 2401.07324) — «performance limitations
  become apparent, particularly with smaller models»; лекарство авторов — **декомпозиция** на planner /
  caller / summarizer с отдельной моделью на роль `[ПРОВЕРЕНО abstract]`. Практический вывод: ниже ~0,5B
  tool-call живёт только как узкий fine-tune под один формат + одно семейство схем; многошаговый агент — нет.

## 4. (в) extractive / grounded summarization

- Прямых ROUGE-чисел для 0,5–1B в первоисточниках нет. Ближайший опубликованный прокси —
  **Gemma-3-270M IT: FACTS Grounding 36.4 против 70.1 у Gemma-3-1B** (карточка google/gemma-3-270m-it;
  строки 270M содержат одну колонку, 1B/4B/12B/27B — четыре) `[ПРОВЕРЕНО с оговоркой о разметке колонок]`.
  ⇒ на 100–300M grounded-суммаризация падает примерно вдвое относительно 1B.
- Там же: SimpleQA 2.2 (270M) vs 4.0 (1B); BBH few-shot 26.7; MMLU-Pro 14.7; GSM8K 62.8 `[ПРОВЕРЕНО]`.
- Llama-3.2-1B у Meta заявлен под summarization как intended use (не измерено отдельно) `[ПРОВЕРЕНО]`.

## 5. (г) классификация / ревью-комментарий

- Класс решается **энкодером на 22M**: PromptGuard 2 22M/86M — mDeBERTa + classification head, прод-гейт
  для промпт-инъекций (PurpleLlama) `[ПРОВЕРЕНО: архитектура]`.
- Generative-классификатор на 0.6B существует: Qwen3Guard-Gen-0.6B (на базе Qwen3-0.6B, 1.19M
  размеченных prompt/response, 3 уровня severity, 119 языков) — SOTA-заявления есть, числа в отчёте
  `[НЕ ПРОВЕРЕНО]`. Llama Guard 3-1B — «1B-parameter model for safety classification» `[ПРОВЕРЕНО]`.
- Gemma-3-270M прямо позиционируется: «not designed for complex conversational use cases»; после fine-tune —
  «text classification, data extraction, sentiment analysis, entity extraction, query routing,
  unstructured to structured text processing, compliance checks» `[ПРОВЕРЕНО]`.

## 6. Вывод: какому классу задач соответствует 44M active

1. **Классификация с фиксированной таксономией** (ревью-комментарий → метка/severity/категория, routing) —
   да, с запасом: класс закрывается 22M-энкодером, 44M active достаточно при условии fine-tune под таксономию.
2. **Короткий структурированный вывод по шаблону** (constrained decoding, 1–3 поля, короткий вход) — да,
   но валидность обеспечивает constrained decoding, а не модель; содержание полей надо валидировать схемой.
3. **Extractive-суммаризация / grounded-ответ** — на грани: на 270M grounded-метрика вдвое ниже 1B (36.4 vs 70.1);
   44M active ≈ уровень 100–270M ⇒ только короткие фрагменты с жёстким окном, с человеком в контуре.
4. **Tool-call / function calling** — нет как общей способности: native-порог ~1B (xLAM 78.94 % при 1.35B),
   <0.5B работает лишь как узкий fine-tune на одном формате (Hammer-0.5B) и без многошаговости.
   Для 44M active применим только 1-шаговый вызов из 1–3 инструментов с фиксированной схемой и внешним
   парсером-валидатором; планирование и выбор инструмента — выше класса.

## 7. Пробелы, которые нельзя закрыть этим проходом
- Живой BFCL-лидерборд — JS-рендер, таблица в `<script>` ⇒ «с какого размера модели **сейчас** в v4»
  не подтверждено; опора на утверждение карточки xLAM (07.2024) + состав Hammer (12.2024).
- Числа Hammer/APIGen/SmolLM2/лидерборда в картинках; карточки PromptGuard-2 и Llama-Guard-3-1B за гейтом.
- Нет ни одного первоисточника с per-size метрикой tool-call для 100–300M — вероятно, потому что таких
  моделей в лидербордах нет (это само по себе ответ на вопрос «с какого размера»).
