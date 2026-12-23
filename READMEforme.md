<div dir="rtl">

# دليل فهم مشروع Paper Translator Agent والمعمارية الخاصة به

نظام إنتاجي لترجمة وشرح الأوراق البحثية العلمية (PDF) إلى اللغة العربية مع وجود **تدخل بشري في المسار (HITL)** في مرحلتين، مبني باستخدام:
`FastAPI` و`Celery` و`LangGraph` و`Supabase (Postgres + S3 Storage)` و`Remote Docling` و`Playwright Chromium` و`KaTeX`.

---

## 1. دورة حياة الطلب من البداية للنهاية

</div>

<div dir="ltr">

```mermaid
flowchart TD
    U[User / Client] -->|1. POST /jobs/upload-url| API[FastAPI + Nginx]
    API -->|Presigned PUT URL| U
    U -->|2. PUT PDF directly| S3[(Supabase Storage S3)]
    U -->|3. POST /jobs/id/start| API
    API -->|Enqueue Celery Task| R[(Redis)]
    R --> W[Celery Worker]
    W --> N1[parse_and_extract_media<br/>Remote Docling /parse + Captions]
    N1 --> N2[extract_prerequisites<br/>HITL #1 interrupt]
    N2 -.->|4. POST /resume/prerequisites| API
    API -.-> W
    W --> N3[generate_style_variants<br/>HITL #2 interrupt]
    N3 -.->|5. POST /resume/style| API
    API -.-> W
    W --> N4[translate_and_enrich<br/>Frozen Glossary + Parallel Sections + Prereq Callouts]
    N4 --> N5[render_pdf_and_upload<br/>QAValidator + BiDi + nh3 + Playwright/KaTeX]
    N5 -->|Upload output.pdf| S3
    U -->|6. GET /jobs/id/download| API
    API -->|Presigned GET URL| U
```

</div>

<div dir="rtl">

---

## 2. تسلسل قراءة الملفات لفهم المشروع صح

لو بتفتح المشروع لأول مرة، اقرأ الملفات بالترتيب التالي من البداية للنهاية:

### الخطوة الأولى: نقطة الدخول والإعدادات
- `src/helpers/config.py`: قراءة كل متغيرات البيئة من ملف `.env` وإعدادات النظام.
- `src/helpers/runtime.py`: تجميع كل المكونات الأساسية (`job_store` و`storage` و`llm` و`pdf_parser` و`pdf_renderer`) في كائن واحد اسمه `Runtime`.
- `src/main.py`: إنشاء تطبيق FastAPI وربط الـ Middlewares ودورة حياة التطبيق (Lifespan).

### الخطوة الثانية: طبقة الـ API (HTTP)
- `src/routes/base.py`: مسارات الفحص `/health` و`/ready`.
- `src/routes/jobs.py`: جميع مسارات دورة حياة المهمة (إنشاء رابط رفع، بدء المهمة، قراءة الحالة، استئناف الخطوتين البشريتين، وتحميل النتيجة).
- `src/routes/schemes/`: نماذج Pydantic لتعريف والتحقق من شكل الطلبات والردود.

### الخطوة الثالثة: التنفيذ في الخلفية (Celery Worker)
- `src/celery_app.py`: إعداد Celery وربطه مع Redis.
- `src/tasks/runtime.py`: تهيئة كائن `Runtime` ومخزن مهام الـ Worker داخل عملية Celery.
- `src/tasks/pipeline.py`: المهام الثلاث الرئيسية في الخلفية (`run_start_job` و`run_resume_prerequisites` و`run_resume_style`) مع منع التكرار وإعادة المحاولة للأخطاء المؤقتة.

### الخطوة الرابعة: عقل التدفق (LangGraph Workflow)
- `src/graph/state.py`: تعريف شكل الحالة المشتركة (`TranslatorState`) التي تنتقل بين المراحل.
- `src/graph/builder.py`: بناء الـ StateGraph وربط المراحل الخمس معًا.
- `src/graph/nodes.py`: المنطق الفعلي لكل مرحلة في خط المعالجة (التحليل، استخراج المصطلحات، توليد الأساليب، الترجمة والشرح، ثم طباعة الـ PDF).
- `src/services/job_sync.py`: مزامنة حالة الـ Graph (أو نقطة التوقف البشرية) مع قاعدة البيانات.

### الخطوة الخامسة: طبقة الذكاء الاصطناعي والـ Prompts
- `src/stores/llm/LLMInterface.py` و`LLMProviderFactory.py`: الواجهة الموحدة والمصنع للاختيار بين مزود Gemini ومزود OpenAI-compatible مثل Ollama/Qwen.
- `src/stores/llm/templates/translator.py`: جميع قوالب الـ Prompts الموحدة.
- `src/controllers/ProcessController.py`: المنسق المسؤول عن تقسيم الـ Markdown واستخراج المصطلحات وبناء القاموس المجمّد وترجمة الأقسام وشرح المصطلحات المجهولة.

### الخطوة السادسة: معالجة الـ PDF والجودة والطباعة
- `src/utils/pdf_parser.py`: إرسال الملف إلى خدمة Docling وتحويل المخرجات إلى Markdown نظيف مع رموز حجز (Placeholders) وفهارس للأشكال والجداول والمعادلات.
- `src/utils/placeholders.py` و`src/utils/terminology.py`: حماية الرموز والمصطلحات التقنية أثناء الترجمة وإصلاح أي نقص.
- `src/utils/parallel.py` و`src/utils/enrichment.py`: توزيع المصطلحات المجهولة على الأقسام وحقن صناديق الشرح داخل النص المترجم.
- `src/utils/qa_validator.py`: الفحص والتصحيح الحتمي للنص المترجم قبل الطباعة.
- `src/utils/pdf_renderer.py`: تحويل النص المترجم إلى HTML آمن ومنسق باللغة العربية، ومعالجة المعادلات عبر KaTeX، ثم الطباعة عبر Playwright Chromium إلى ملف `output.pdf`.

### الخطوة السابعة: التخزين وقاعدة البيانات والبنية التحتية
- `src/stores/storage/providers/S3StorageProvider.py`: التعامل مع Supabase Storage عبر بروتوكول S3.
- `src/models/`: حفظ المهام والأصول والقاموس وسجل مهام الـ Worker.
- `docker/` و`sql/` و`running_LLM_from_OLLAMA_and_Docling.ipynb`: ملفات التشغيل عبر Docker ومخطط قاعدة البيانات ودفتر Colab.

---

## 3. القرارات التصميمية ولماذا اخترناها

| القرار التصميمي | سبب اختياره |
| --- | --- |
| **استخدام روابط S3 مؤقتة للرفع والتحميل (Presigned URLs)** | العميل يرفع `source.pdf` ويحمّل `output.pdf` مباشرة من وإلى Supabase Storage دون تمرير ملفات ضخمة عبر FastAPI، مما يحافظ على الـ API خفيفًا وبلا حالة داخلية (Stateless) وقابلًا للتوسع الأفقي. |
| **استخدام Celery + Redis مع مفاتيح منع التكرار (Idempotency Keys)** | ترجمة الأوراق قد تستغرق عدة دقائق؛ فصلها في مهام خلفية يمنع انتهاء مهلة HTTP. كما أن الحجز الذري عبر `idempotency_key` يمنع تشغيل نفس المهمة مرتين عند تكرار الطلب أو إعادة المحاولة. |
| **استخدام LangGraph مع Postgres Checkpointer ومجمع اتصالات `psycopg-pool`** | خطوات التدخل البشري تتوقف عبر `interrupt()` وتنتظر قرار المستخدم لاحقًا. حفظ الحالة في Postgres يسمح لأي Worker باستئناف المهمة حتى بعد إعادة التشغيل دون الاعتماد على ذاكرة السيرفر. |
| **تشغيل خدمة Docling عن بُعد في Colab بدلًا من التشغيل المحلي** | نماذج تحليل التخطيط والجداول والمعادلات تحتاج كارت شاشة GPU ومساحة ضخمة. تشغيلها عن بُعد يُبقي صورة Docker خفيفة وسريعة، وتُرجع عناصر منظمة مع الإحداثيات (`bbox`) وصور عالية الدقة (`2.0x`) مما يمنع تسرّب النصوص داخل الرسوم ويمنع أي خلط في ترتيب الصور والجداول. |
| **حماية الصور والجداول والمعادلات برموز ثابتة (Placeholders)** | نماذج اللغة قد تفسد المعادلات الطويلة أو جداول HTML أو روابط الصور أثناء الترجمة. استبدالها برموز مثل `{{FIG_XXX}}` و`{{TABLE_XXX}}` و`{{MATH_XXX}}` مرتبطة بقاموس ثابت يضمن عدم ضياع أو تبديل أي عنصر، مع إمكانية إعادته تلقائيًا إذا نسيه النموذج. |
| **بناء قاموس مجمّد (Frozen Glossary) قبل الترجمة المتوازية** | ترجمة الأقسام بالتوازي تسرّع التنفيذ عدة أضعاف، ولكن بدون قاموس موحد سيترجم كل قسم نفس المصطلح بكلمة عربية مختلفة. بناء القاموس أولًا يوحّد المصطلحات على مستوى الورقة بالكامل، مع استخدام `Semaphore` للتحكم في التزامن. |
| **حقن صناديق شرح المصطلحات برمجيًا بعد الترجمة وليس عبر النموذج** | الطلب من النموذج حقن صناديق الشرح داخل الترجمة يؤدي أحيانًا لتكرارها أو تجاهلها. فصل الحقن برمجيًا في `enrichment.py` مع بحث مرن بالاسم الإنجليزي والاختصار والترجمة العربية (مع اختيار أول قسم فعلي بعد الملخص كخيار احتياطي) يضمن ظهور كل مصطلح مجهول مرة واحدة فقط وبشكل موحد دون التداخل مع عنوان الورقة أو أسماء المؤلفين. |
| **الطباعة عبر Playwright Chromium (بدون إنترنت) + KaTeX محلي + `nh3` + عزل BiDi** | مكتبات طباعة PDF التقليدية تعاني مع اللغة العربية والمعادلات. المتصفح يعطي طباعة دقيقة مع معادلات KaTeX محلية لا تحتاج إنترنت. كما أن تنظيف الـ HTML عبر `nh3` وتقييد الشبكة على مجلد العمل فقط يمنعان ثغرات XSS وSSRF وLFI، وعزل العبارات الإنجليزية والروابط بوسم `<bdi dir="ltr">` يمنع انقلاب ترتيب الكلمات والأرقام. |
| **فصل طبقة التخزين واستخدام `typing.Protocol`** | البيانات الوصفية في Supabase REST ونقاط الحفظ في Postgres والملفات في S3؛ وتعريف الواجهات باستخدام `Protocol` يسمح بتشغيل جميع الاختبارات (102 اختبار) ببدائل في الذاكرة خلال ثوانٍ دون الحاجة لاتصال فعلي بـ Supabase أو إنترنت. |
| **تنظيف الملفات المؤقتة فورًا (`try/finally` + `tmpfs`)** | كل عملية تحليل أو طباعة تستخدم مجلدًا مستقلًا داخل `tmp/<job_id>/` يُحذف فورًا عند الانتهاء أو الخطأ، وفي Docker يُربط `/app/tmp` كقرص مؤقت في الذاكرة (`tmpfs`) لمنع امتلاء القرص نهائيًا. |
| **المراقبة والأمان الجاهزان للإنتاج** | سجلات بصيغة JSON مربوطة برقم المهمة `job_id`، ومقاييس Prometheus عبر Middleware خفيف محجوب خارجيًا في Nginx، مع تحديد معدل الطلبات (Rate Limiting) ودعم اختياري لمفاتيح `API_KEYS`. |

---

## 4. شرح كل ملف وأهم الدوال فيه باختصار

### أولًا: نقطة الدخول ومسارات الـ API (`src/main.py` و`src/routes/`)

| الملف | الوظيفة باختصار | أهم الدوال والكلاسات |
| --- | --- | --- |
| `src/main.py` | بناء تطبيق FastAPI وربط الـ Middlewares والمسارات ودورة حياة التطبيق. | `create_app()` إنشاء التطبيق؛ `lifespan()` فتح وإغلاق الاتصالات؛ `attach_runtime()` ربط الـ Runtime؛ `JobContextMiddleware` حقن `job_id` في السجلات؛ `APIKeyMiddleware` التحقق الاختياري من مفتاح الـ API. |
| `src/routes/base.py` | مسارات التحقق من حيوية وجاهزية الخادم. | `health()` فحص سريع لحياة التطبيق؛ `ready()` فحص جاهزية Supabase وPostgres وRedis وS3 مع تخزين مؤقت للنتيجة. |
| `src/routes/jobs.py` | جميع المسارات الخاصة بإدارة مهام الترجمة. | `create_upload_url()` إنشاء مهمة ورابط رفع مؤقت؛ `start_job()` التحقق من ملف الـ PDF وإطلاق المعالجة؛ `get_job_state()` إرجاع الحالة وبيانات التدخل البشري؛ `get_job_status()` إرجاع الحالة وسجل مهام Celery؛ `resume_prerequisites()` استئناف الخطوة البشرية الأولى؛ `resume_style()` استئناف الخطوة البشرية الثانية؛ `download_result()` إنشاء رابط تحميل `output.pdf`؛ `sync_job_from_graph()` مزامنة الحالة. |
| `src/routes/schemes/jobs.py` | نماذج Pydantic لطلبات وردود المهام. | `UploadUrlRequest`، `UploadUrlResponse`، `StartJobRequest`، `JobStateResponse`، `WorkerTaskStatus`، `JobStatusResponse`، `DownloadResponse`. |
| `src/routes/schemes/hitl.py` | نماذج استئناف خطوات التدخل البشري والتحقق من حدود المدخلات. | `PrerequisiteResumeRequest` (يتحقق عبر `validate_partition` من عدم تعارض المصطلحات المعروفة والمجهولة والحد الأقصى لطول النص)؛ `StyleResumeRequest`. |
| `src/routes/schemes/prerequisites.py` | نماذج المصطلحات التمهيدية المستخرجة من الورقة. | `PrerequisiteCategory`، `PrerequisiteItem`، `PrerequisiteExtraction`. |
| `src/routes/schemes/styles.py` | نماذج أنماط الترجمة الأربعة المقترحة للمستخدم. | `StyleVariant`، `StyleVariantExtraction`. |

---

### ثانيًا: مهام الخلفية (`src/celery_app.py` و`src/tasks/`)

| الملف | الوظيفة باختصار | أهم الدوال والكلاسات |
| --- | --- | --- |
| `src/celery_app.py` | إعداد تطبيق Celery وربطه بـ Redis وتفعيل JSON و`acks_late`. | تهيئة `celery_app` وإعداد السجلات. |
| `src/tasks/runtime.py` | إدارة نسخة واحدة (Singleton) من `Runtime` ومخزن مهام الـ Worker داخل العملية. | `get_worker_runtime()`، `set_worker_runtime()` (للاختبارات)، `get_task_store()`. |
| `src/tasks/pipeline.py` | المهام الفعلية التي تشغّل وتستأنف LangGraph مع منع التكرار وإعادة المحاولة للأخطاء المؤقتة فقط. | `run_start_job()` بدء الـ Graph؛ `run_resume_prerequisites()` استئناف المرحلة الأولى عبر `Command(resume=...)`؛ `run_resume_style()` استئناف المرحلة الثانية حتى توليد الـ PDF. |

---

### ثالثًا: مخطط التنفيذ والخدمات (`src/graph/` و`src/services/`)

| الملف | الوظيفة باختصار | أهم الدوال والكلاسات |
| --- | --- | --- |
| `src/graph/state.py` | تعريف هيكل الحالة المشتركة بين جميع المراحل. | `TranslatorState` يحمل مفاتيح S3 وفهارس الأصول والمصطلحات والأسلوب المختار والقاموس والنص المترجم. |
| `src/graph/progress.py` | ثوابت نسب التقدم من `0.0` إلى `1.0` لكل مرحلة. | `PROGRESS_QUEUED` حتى `PROGRESS_COMPLETED`. |
| `src/graph/builder.py` | تجميع الـ StateGraph وربط المراحل بالترتيب. | `build_graph()` بناء وتجميع الـ Graph مع الـ Checkpointer؛ `thread_config()` توليد معرف الجلسة للمهمة. |
| `src/graph/nodes.py` | تنفيذ المراحل الخمس الرئيسية في خط الترجمة. | `parse_and_extract_media()` تحليل الـ PDF عبر Docling وترجمة التعليقات التوضيحية مع إعادة محاولة إذا عادت إنجليزية؛ `extract_prerequisites()` استخراج المصطلحات والتوقف للتدخل البشري؛ `generate_style_variants()` توليد 4 أساليب والتوقف للاختيار؛ `translate_and_enrich()` بناء القاموس المجمّد وترجمة الأقسام بالتوازي وحقن الشروحات؛ `render_pdf_and_upload()` تشغيل الفحص والطباعة ورفع الملف؛ `merge_short_heading_sections()` و`split_sections()` و`pick_representative_paragraph()`. |
| `src/services/job_sync.py` | مزامنة حالة المهمة في قاعدة البيانات مع آخر لقطة محفوظة في LangGraph. | `interrupt_payload()` استخراج بيانات نقطة التوقف؛ `sync_job()` تحديث سجل المهمة في قاعدة البيانات. |

---

### رابعًا: طبقة الذكاء الاصطناعي والـ Prompts (`src/controllers/` و`src/stores/llm/`)

| الملف | الوظيفة باختصار | أهم الدوال والكلاسات |
| --- | --- | --- |
| `src/controllers/ProcessController.py` | المنسق الدوميني لجميع استدعاءات نموذج اللغة مع التقسيم والتحقق من الحروف غير العربية/الإنجليزية. | `TranslatorLLM`: `estimate_tokens()`، `chunk_markdown()`، `extract_prerequisites()`، `generate_style_variants()`، `build_frozen_glossary_async()`، `translate_section()`، `explain_unknown_prerequisites()`. |
| `src/stores/llm/LLMInterface.py` | الواجهة القياسية التي يلتزم بها أي مزود نموذج لغة. | `LLMProvider` (يحدد دوال توليد النص والـ Structured Output بشكل متزامن وغير متزامن). |
| `src/stores/llm/LLMProviderFactory.py` | مصنع يختار المزود المناسب حسب قيمة `LLM_PROVIDER`. | `LLMFactory.create()` يُرجع `GeminiProvider` أو `OpenAIProvider`. |
| `src/stores/llm/providers/GeminiProvider.py` | مزود Google Gemini مع التحكم في التزامن وإعادة المحاولة. | `gemini_json_schema()` تنظيف الـ Schema لتوافق Gemini؛ `GeminiProvider`. |
| `src/stores/llm/providers/OpenAIProvider.py` | مزود OpenAI-compatible للاتصال مع Ollama أو Qwen أو vLLM مع استخلاص آمن للـ JSON. | `extract_json_payload()` استخراج JSON حتى لو أضاف النموذج نصًا قبله أو بعده؛ `OpenAIProvider`. |
| `src/stores/llm/templates/translator.py` | جميع قوالب الـ Prompts الموحدة في مكان واحد. | `render_prerequisite_extraction()`، `render_style_variant()`، `render_frozen_glossary()`، `render_explain_prerequisites()`، `render_caption_translation()`، `render_translate_section()`. |

---

### خامسًا: التخزين وقواعد البيانات (`src/stores/storage/` و`src/models/`)

| الملف | الوظيفة باختصار | أهم الدوال والكلاسات |
| --- | --- | --- |
| `src/stores/storage/StorageInterface.py` | عقد التخزين (`Protocol`) لفك الارتباط المباشر بمكتبة boto3. | `StorageProtocol` (`job_key`، `upload`، `download`، `exists`، `generate_presigned_url`، `ping`، والرفع/التحميل المتوازي). |
| `src/stores/storage/providers/S3StorageProvider.py` | عميل S3 لـ Supabase Storage مع القراءة والكتابة المباشرة من القرص والحماية ضد اختراق المسارات. | `StorageClient`: `job_key()`، `validate_key()`، `upload_file()`، `download_file()`، `exists()`، `get_object_size()`، `generate_presigned_url()`، `upload_files_parallel()`، `download_files_parallel()`، `ping()`. |
| `src/models/BaseDataModel.py` | عميل HTTP موحد للتواصل مع Supabase PostgREST مع مجمع اتصالات وإعادة محاولة. | `SupabaseRestClient` (`request()` و`close()`) و`SupabaseRestError`. |
| `src/models/JobModel.py` | تمثيل سجل المهمة والأصول ونسخة الذاكرة المستخدمة في الاختبارات. | `JobRecord`، `JobAsset`، `JobStore` (عمليات القراءة والكتابة والكاش وتسجيل الأصول وقرارات HITL والقاموس). |
| `src/models/SupabaseJobModel.py` | نسخة الإنتاج لحفظ المهام والأصول والقاموس في Supabase مع تحديث جزئي وإدخال مجمّع. | `SupabaseJobStore` (ينفذ نفس واجهة `JobStore` عبر PostgREST). |
| `src/models/job_model_factory.py` | مصنع للاختيار بين التخزين في الذاكرة وتخزين Supabase. | `build_job_store()`. |
| `src/models/WorkerTaskModel.py` | تتبع مهام Celery ومنع التكرار بالحجز الذري، مع إعادة التعيين عند إعادة المحاولة بعد الفشل. | `WorkerTaskRecord`، `MemoryWorkerTaskStore`، `SupabaseWorkerTaskStore` (`claim`، `reset_for_job`، `mark_succeeded`، `mark_failed`، `get_by_key`، `list_for_job`)، `build_worker_task_store()`. |
| `src/models/assets.py` | دوال مساعدة لتسجيل الملفات وقرارات HITL والقاموس في قاعدة البيانات. | `record_storage_asset()`، `record_storage_assets()`، `record_hitl_decision()`، `save_glossary()`. |
| `src/models/enums/` | ثوابت منظمة (`StrEnum`) لحالات المهمة والردود وأنواع الملفات. | `JobStatusEnum`، `ResponseEnum`، `StorageEnum`. |
| `src/models/db_schemes/translator/` | ملفات الترحيل (Migrations) الخاصة بـ Alembic لقاعدة البيانات. | `alembic/env.py` و`versions/0001_phase3_schema.py` (`upgrade` و`downgrade`). |

---

### سادسًا: أدوات معالجة الـ PDF والجودة والطباعة (`src/utils/`)

| الملف | الوظيفة باختصار | أهم الدوال والكلاسات |
| --- | --- | --- |
| `src/utils/pdf_parser.py` | إرسال ملف PDF إلى Docling وتحويل العناصر إلى Markdown نظيف ورموز Placeholders وفهارس، مع حجب النصوص الداخلية للرسوم. | `RemoteDoclingClient.extract()`، `normalize_remote_parse()`، `map_structured_items()`، `PdfParser.parse_and_store()`، `protect_inline_math()`، `share_figure_captions()`، `number_reference_entries()`، `split_parsed_sections()`، `is_page_number()`، `is_arxiv_watermark()`. |
| `src/utils/pdf_renderer.py` | إعادة حقن الصور والجداول والمعادلات، تصحيح الـ LaTeX، عزل BiDi للعبارات الإنجليزية والروابط، التنظيف عبر `nh3`، والطباعة بـ Playwright Chromium وKaTeX المحلي. | `PdfRenderer.render()`، `normalize_latex_for_katex()`، `sanitize_rendered_html()`، `wrap_bidi_html()`، `repair_wrapped_urls()`، `escape_comparisons()`، `unescape_markup()`، `split_references_and_appendix()`. |
| `src/utils/placeholders.py` | إنشاء وحماية وإصلاح رموز الصور والجداول والمعادلات وفك الرموز الهاربة من النص المترجم. | `fig_token()`، `table_token()`، `math_token()`، `protect_tokens()`، `restore_tokens()`، `missing_placeholders()`، `restore_missing_placeholders()`، `repair_inline_placeholders()`، `strip_invented_image_placeholders()`، `unescape_llm_text()`، `unescape_html_entities()`، `allowed_figure_tokens()`. |
| `src/utils/enrichment.py` | تنسيق وحقن صناديق شرح المصطلحات المجهولة بالبحث المتعدد ومنع تكرارها. | `inject_prerequisite_explanations()`، `first_mention_index()`، `format_prereq_block()`، `dedupe_prereq_blocks()`، `normalize_term()`، `arabic_fallback_explanation()`. |
| `src/utils/parallel.py` | إسناد كل مصطلح مجهول لأول قسم مناسب (مع التوجيه لأول قسم فعلي بعد الملخص عند عدم التطابق) وتشغيل المهام بالتوازي مع حفظ الترتيب. | `assign_prerequisites_to_sections()`، `gather_indexed()`. |
| `src/utils/qa_validator.py` | الفحص والتصحيح الحتمي قبل الطباعة (الأرقام المقلوبة، الحروف الصينية/اليابانية، التعليقات المكررة، بقايا JSON). | `QAValidator.validate_and_fix()`، `extract_source_numbers()`، `contains_cjk()`، `strip_cjk()`، `strip_duplicate_captions()`. |
| `src/utils/prerequisite_filter.py` | تنقية قائمة المصطلحات وحذف المواضيع العامة جدًا مثل AI وML ومنع التكرار. | `filter_prerequisites()`، `is_umbrella_label()`، `normalize_label()`، `slugify()`. |
| `src/utils/terminology.py` | إصلاح التحريفات الشائعة في المصطلحات التقنية بعد الترجمة مع الحفاظ على حدود الكلمات. | `preserve_technical_terms()`. |
| `src/utils/checkpointer.py` | إنشاء وإغلاق الـ Checkpointer سواء بـ Postgres مع Pool أو بالذاكرة للاختبارات. | `build_checkpointer()`، `close_checkpointer()`. |
| `src/utils/markdown_sections.py` | تعبيرات نمطية مشتركة للتعرف على العناوين وأقسام المراجع. | `HEADING_RE`، `REF_HEADING_RE`، `is_short_heading_text()`. |
| `src/utils/metrics.py` | جمع مقاييس Prometheus عبر Middleware خفيف يستخدم قوالب المسارات لتقليل الاستهلاك. | `PrometheusMiddleware`، `setup_metrics()`. |
| `src/utils/temp_cleanup.py` | حذف مجلدات العمل المؤقتة مع إعادة محاولة على Windows وحذف المجلدات الفارغة. | `cleanup_temp_dir()`. |

---

### سابعًا: المساعدات المشتركة (`src/helpers/`)

| الملف | الوظيفة باختصار | أهم الدوال والكلاسات |
| --- | --- | --- |
| `src/helpers/config.py` | قراءة والتحقق من جميع متغيرات البيئة عبر `pydantic-settings`. | `Settings`، `get_settings()`. |
| `src/helpers/runtime.py` | تجميع وربط جميع المكونات (Dependency Injection). | `Runtime`، `build_runtime()`. |
| `src/helpers/protocols.py` | تعريف الواجهات (`Protocol`) لفك الارتباط وتسهيل الاختبار. | `JobStoreProtocol`، `TranslatorLLMProtocol`، `PdfParserProtocol`، `PdfRendererProtocol`. |
| `src/helpers/async_utils.py` | تشغيل الدوال غير المتزامنة بأمان من داخل كود متزامن. | `run_async()`. |
| `src/helpers/retry.py` | محرك إعادة المحاولة بتأخير تصاعدي عشوائي (Exponential Backoff + Jitter). | `default_backoff()`، `retry_sync()`، `retry_async()`. |
| `src/helpers/db.py` | تطبيع رابط Postgres وإضافة `sslmode=require` تلقائيًا لسيرفرات Supabase. | `normalize_database_url()`. |
| `src/helpers/logging.py` | تهيئة السجلات بصيغة JSON وربط `job_id` تلقائيًا بكل سطر سجل. | `configure_logging()`، `bind_job_id()`، `JsonLogFormatter`. |
| `src/helpers/tracing.py` | تفعيل تتبع LangSmith مع خيار إخفاء المدخلات والمخرجات الحساسة. | `configure_tracing()`. |

---

### ثامنًا: البنية التحتية وقاعدة البيانات والاختبارات

- `docker/Dockerfile`: يبني صورة Docker مبنية على `python:3.12-slim-bookworm` مع خطوط Noto العربية وPlaywright Chromium، ويعمل بمستخدم غير جذري (`app`).
- `docker/docker-compose.yml`: يشغّل 6 خدمات هي: `redis` (بكلمة مرور)، و`api`، و`worker` (مع قرص ذاكرة مؤقت `tmpfs` لمجلد `/app/tmp`)، و`nginx` (على المنفذ `8080` مع Rate Limiting وحجب `/metrics`)، و`prometheus` (`9090`)، و`grafana` (`3001`).
- `docker/nginx/default.conf`: إعدادات الـ Reverse Proxy وحدود الطلبات وحماية مسار المقاييس.
- `docker/prometheus/` و`docker/grafana/`: إعدادات جمع المقاييس ولوحة المراقبة الجاهزة.
- `sql/phase3_supabase.sql`: تعريف جداول قاعدة البيانات (`jobs` و`job_assets` و`hitl_decisions` و`glossary_entries` و`worker_tasks`).
- `sql/checkpoint_cleanup.sql`: استعلام دوري لتنظيف نقاط الحفظ القديمة للمهام المنتهية أو الفاشلة.
- `running_LLM_from_OLLAMA_and_Docling.ipynb`: دفتر Colab يشغّل نموذج `qwen4:35b-a3b` عبر Ollama (مع Flash Attention ونافذة سياق `262144`) بالإضافة لخادم Docling عبر أنفاق Cloudflare.
- `src/assets/`: خطوط Noto ومكتبة KaTeX `0.16.11` كاملة محليًا.
- `tests/`: مجموعة اختبارات شاملة (102 اختبار) تشمل اختبارات الوحدة، واختبارات الـ API، والأمان، والأداء، والطباعة الفعلية بـ Playwright، واختبارات Golden لضمان عدم حدوث أي تراجع.

---

## 5. التشغيل السريع

### التشغيل الكامل عبر Docker Compose

</div>

<div dir="ltr">

```powershell
copy .env.example .env
# Edit .env and set Supabase credentials, OPENAI_BASE_URL, OPENAI_MODEL, and DOCLING_PARSE_URL
docker compose --env-file .env -f docker/docker-compose.yml up -d --build
```

</div>

<div dir="rtl">

- **توثيق Swagger (عبر Nginx):** `http://127.0.0.1:8080/docs`
- **فحص الحياة والجاهزية:** `http://127.0.0.1:8080/health` و`http://127.0.0.1:8080/ready`
- **لوحة Prometheus:** `http://127.0.0.1:9090`
- **لوحة Grafana:** `http://127.0.0.1:3001`
- **إيقاف جميع الخدمات:** `docker compose --env-file .env -f docker/docker-compose.yml down`

### تشغيل الاختبارات محليًا

</div>

<div dir="ltr">

```powershell
.\.venv\Scripts\Activate.ps1
pytest -q
```

</div>

<div dir="rtl">

### تسلسل استدعاء الـ Endpoints لتجربة ترجمة ورقة كاملة

1. `POST /jobs/upload-url` — إنشاء المهمة والحصول على `job_id` ورابط الرفع `upload_url`.
2. `PUT <upload_url>` — رفع ملف الـ PDF مباشرة مع الترويسة `Content-Type: application/pdf`.
3. `POST /jobs/{job_id}/start` — بدء تحليل الورقة واستخراج المصطلحات التمهيدية.
4. `GET /jobs/{job_id}/state` — قراءة قائمة المصطلحات المستخرجة (نقطة التدخل البشري الأولى).
5. `POST /jobs/{job_id}/resume/prerequisites` — إرسال `known_ids` و`unknown_ids` و`custom_unknown_terms`.
6. `GET /jobs/{job_id}/state` — قراءة الأساليب الأربعة المقترحة للترجمة (نقطة التدخل البشري الثانية).
7. `POST /jobs/{job_id}/resume/style` — اختيار `style_id` وبدء الترجمة والشرح وطباعة الـ PDF.
8. `GET /jobs/{job_id}/download` — الحصول على رابط التحميل المؤقت لملف `output.pdf`.

</div>
