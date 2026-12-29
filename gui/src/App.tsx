import { useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import './App.css'

const INFERENCE_URL = 'http://localhost:81/inference'
const SEARCH_HEALTH_URL = 'http://localhost:81/health'
const FEEDBACK_URL = 'http://localhost:8000/user_feedback'
const EVAL_URL = 'http://localhost:8000/evaluation_entries'
const STATUS_URL = 'http://localhost:8000/status'
const STEPS = ['Learning goals', 'Study period', 'Preferences']
const MAX_LENGTH = 500

export type Period = 1 | 2 | 3 | 4
export type Rating = 'good' | 'bad'
export type Language = 'swedish' | 'english' | 'both'
export type CourseLevel = 'basic' | 'advanced' | 'both'
export type RetrievalMethod = 'keyword' | 'semantic'
type HistoricalMethod = RetrievalMethod | 'hybrid'
type EvalMethod = HistoricalMethod | 'any'
const METHODS: readonly [RetrievalMethod, string][] = [['keyword', 'Keyword'], ['semantic', 'Semantic']]
const EVAL_METHODS: readonly [HistoricalMethod, string][] = [...METHODS, ['hybrid', 'Hybrid']]
const methodLabel = (method: HistoricalMethod) => EVAL_METHODS.find(([key]) => key === method)?.[1] ?? method

export interface InferenceConstraints {
  max_total_credits: number | null
  course_level?: Exclude<CourseLevel, 'both'>
  course_language: Language
  no_exams: boolean
  project_included: boolean
  exact_credits: boolean
  require_all_periods: boolean
}

export interface InferenceRequest {
  learning_goal: string
  periods: Period[]
  constraints: InferenceConstraints
  method: RetrievalMethod
  top_k: number
}

export interface Course {
  code: string
  name: string
  credits?: number | null
  periods?: Period[] | null
  course_level?: string | null
  course_language?: string | null
  no_exams?: boolean | null
  project_included?: boolean | null
  url: string
}

export interface StudyPlan {
  rank: number
  title: string
  explanation: string
  courses: Course[]
}

export interface InferenceResponse {
  // The evaluation API returns the integer ID of the saved entry.
  query_id?: number | null
  plans: StudyPlan[]
}

export interface FeedbackRequest {
  id: number
  user_feedback: -1 | 1
}

export interface FeedbackResponse {
  success: boolean
  message?: string
}

export interface ApiError {
  message: string
}

interface FormState {
  retrieval_method: RetrievalMethod
  learning_goal: string
  periods: Period[]
  max_total_credits: string
  course_language: Language | ''
  course_level: CourseLevel
  no_exams: boolean
  project_included: boolean
  exact_credits: boolean
  require_all_periods: boolean
}

const PERIODS: readonly Period[] = [1, 2, 3, 4]
const COURSE_LEVELS: readonly [CourseLevel, string][] = [
  ['basic', 'Basic level'],
  ['advanced', 'Advanced level'],
  ['both', 'Both'],
]
const RATINGS = [['good', '👍 Good'], ['bad', '👎 Bad']] as const

const initialForm = (): FormState => ({
  retrieval_method: 'semantic',
  learning_goal: '',
  periods: [],
  max_total_credits: '',
  course_language: '',
  course_level: 'both',
  no_exams: false,
  project_included: false,
  exact_credits: false,
  require_all_periods: false,
})

async function postJson(
  url: string,
  payload: InferenceRequest | FeedbackRequest,
  expectJson = true,
): Promise<unknown> {
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!response.ok) {
    let detail = ''
    try {
      const body: unknown = await response.json()
      if (isRecord(body) && typeof body.message === 'string') detail = body.message
      else if (isRecord(body) && typeof body.error === 'string') detail = body.error
      else if (isRecord(body) && typeof body.detail === 'string') detail = body.detail
      else if (isRecord(body) && Array.isArray(body.detail)) {
        const first = body.detail.find(item => isRecord(item) && typeof item.msg === 'string')
        if (isRecord(first) && typeof first.msg === 'string') detail = first.msg.replace(/^Value error, /i, '')
      }
    } catch { /* An error response need not contain JSON. */ }
    throw new Error(detail || `Request failed (HTTP ${response.status}).`)
  }
  return expectJson ? response.json() : null
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isText(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0
}

function isPeriod(value: unknown): value is Period {
  return typeof value === 'number' && PERIODS.some(period => period === value)
}

function safeUrl(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined
  // Accept a plain URL or a Markdown link if the API supplies one.
  const trimmed = value.trim()
  const markdown = /^\[[^\]\r\n]*\]\(\s*(https?:\/\/[^\s)]+)(?:\s+"[^"\r\n]*")?\s*\)$/i.exec(trimmed)
  try {
    const url = new URL(markdown?.[1] ?? trimmed)
    return ['http:', 'https:'].includes(url.protocol) ? url.href : undefined
  } catch { return undefined }
}

function validCourse(value: unknown): value is Course {
  return isRecord(value) && isText(value.name) && isText(value.code) &&
    isText(value.url) && safeUrl(value.url) !== undefined &&
    (value.credits == null || (typeof value.credits === 'number' &&
      Number.isFinite(value.credits) && value.credits >= 0)) &&
    (value.periods == null || (Array.isArray(value.periods) && value.periods.every(isPeriod))) &&
    (value.course_level == null || typeof value.course_level === 'string') &&
    (value.course_language == null || typeof value.course_language === 'string') &&
    (value.no_exams == null || typeof value.no_exams === 'boolean') &&
    (value.project_included == null || typeof value.project_included === 'boolean')
}

function validPlan(value: unknown): value is StudyPlan {
  return isRecord(value) && typeof value.rank === 'number' &&
    Number.isInteger(value.rank) && value.rank > 0 &&
    isText(value.title) && isText(value.explanation) &&
    Array.isArray(value.courses) && value.courses.every(validCourse)
}

function validResult(data: unknown): data is InferenceResponse {
  return isRecord(data) &&
    (data.query_id == null || (typeof data.query_id === 'number' &&
      Number.isInteger(data.query_id) && data.query_id > 0)) &&
    Array.isArray(data.plans) &&
    data.plans.every(validPlan) &&
    new Set(data.plans.map(plan => plan.rank)).size === data.plans.length
}

type Page = 'planner' | 'evaluation' | 'status'

function currentPage(): Page {
  switch (window.location.hash) {
    case '#evaluation': return 'evaluation'
    case '#status': return 'status'
    default: return 'planner'
  }
}

function App() {
  const [page, setPage] = useState<Page>(currentPage)
  useEffect(() => {
    const onHashChange = () => setPage(currentPage())
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])
  const [submitted, setSubmitted] = useState<InferenceRequest | null>(null)
  const [form, setForm] = useState<FormState>(initialForm)
  const [step, setStep] = useState(0)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<InferenceResponse | null>(null)
  const [feedback, setFeedback] = useState<Rating | ''>('')
  const [feedbackLoading, setFeedbackLoading] = useState(false)
  const [feedbackSent, setFeedbackSent] = useState(false)
  const [feedbackError, setFeedbackError] = useState('')

  function update<K extends keyof FormState>(key: K, value: FormState[K]) {
    setForm(previous => ({ ...previous, [key]: value }))
    setError('')
  }

  function selectPeriod(period: Period) {
    setForm(previous => ({ ...previous, periods: [period] }))
    setError('')
  }

  function englishRequired(level: CourseLevel) {
    return level !== 'basic'
  }

  function updateLevel(level: CourseLevel) {
    setForm(previous => ({
      ...previous,
      course_level: level,
      course_language: englishRequired(level) && previous.course_language === 'swedish'
        ? 'english'
        : previous.course_language,
    }))
    setError('')
  }

  function validateStep(index: number) {
    if (index === 0 && (!form.learning_goal.trim() || form.learning_goal.length > MAX_LENGTH)) {
      return 'Describe what you want to learn using 1–500 characters.'
    }
    if (index === 1) {
      if (form.periods.length !== 1) return 'Select one study period.'
    }
    if (index === 2) {
      if (form.max_total_credits !== '' && (!Number.isFinite(Number(form.max_total_credits)) || Number(form.max_total_credits) <= 0)) {
        return 'Enter a positive maximum number of credits or leave the field empty.'
      }
      if (form.course_language === '') return 'Select a course language.'
      if (englishRequired(form.course_level) && form.course_language === 'swedish') {
        return 'Advanced-level courses at KTH are taught in English. Allow English or both languages.'
      }
    }
    return ''
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (loading) return
    setError('')
    const problem = validateStep(step)
    if (problem) { setError(problem); return }
    if (step < STEPS.length - 1) { setStep(step + 1); return }

    // Validate the entire form before sending, not only the current step.
    for (let index = 0; index < STEPS.length; index++) {
      const issue = validateStep(index)
      if (issue) { setStep(index); setError(issue); return }
    }

    if (form.course_language === '') return

    const payload: InferenceRequest = {
      learning_goal: form.learning_goal.trim(),
      periods: form.periods,
      constraints: {
        max_total_credits: form.max_total_credits === '' ? null : Number(form.max_total_credits),
        // Both means no level constraint; the API does not document a "both" value.
        ...(form.course_level === 'both' ? {} : { course_level: form.course_level }),
        course_language: form.course_language,
        no_exams: form.no_exams,
        project_included: form.project_included,
        exact_credits: form.max_total_credits !== '' && form.exact_credits,
        require_all_periods: false,
      },
      method: form.retrieval_method,
      top_k: 5,
    }

    await runInference(payload)
  }

  async function runInference(payload: InferenceRequest) {
    if (loading || feedbackLoading) return
    setError('')
    setLoading(true)
    try {
      const data = await postJson(INFERENCE_URL, payload)
      if (!validResult(data)) {
        console.error(data)
        throw new Error('The server returned an invalid response format.')
      }
      setResult({ ...data, plans: [...data.plans].sort((a, b) => a.rank - b.rank) })
      setSubmitted(payload)
      setFeedback('')
      setFeedbackSent(false)
      setFeedbackError('')
    } catch (err) {
      setError(err instanceof TypeError
        ? 'Could not reach the search service. Check that it is running and allows requests from this site.'
        : err instanceof Error ? err.message : 'Something went wrong. Please try again.')
    } finally { setLoading(false) }
  }

  async function sendFeedback(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!result?.query_id || !result.plans.length || !feedback || loading || feedbackLoading || feedbackSent) return
    setFeedbackError('')
    setFeedbackLoading(true)
    try {
      // Any successful HTTP 2xx response acknowledges feedback (including 204).
      await postJson(FEEDBACK_URL, {
        id: result.query_id,
        user_feedback: feedback === 'good' ? 1 : -1,
      }, false)
      setFeedbackSent(true)
    } catch (err) {
      setFeedbackError(err instanceof TypeError
        ? 'Could not reach the feedback service. Please try again.'
        : err instanceof Error ? err.message : 'Could not send feedback. Please try again.')
    } finally { setFeedbackLoading(false) }
  }

  function newRequest() {
    setForm(initialForm())
    setStep(0)
    setResult(null)
    setSubmitted(null)
    setError('')
    setFeedback('')
    setFeedbackSent(false)
    setFeedbackError('')
  }

  return (
    <main className="planner">
      <header className="site-header">
        <div className="brand"><span className="brand-mark" aria-hidden="true">↗</span> Course Planner</div>
        <nav className="site-nav" aria-label="Main navigation">
          <a href="#planner" aria-current={page === 'planner' ? 'page' : undefined}>Course planner</a>
          <a href="#evaluation" aria-current={page === 'evaluation' ? 'page' : undefined}>Evaluation</a>
          <a href="#status" aria-current={page === 'status' ? 'page' : undefined}>Status</a>
        </nav>
      </header>

      {page === 'status' ? <StatusPage /> : page === 'evaluation' ? <EvaluationPage /> : !result ? (
        <section className="form-view" aria-labelledby="page-title">
          <div className="intro">
            <p className="eyebrow">Personalized study planning</p>
            <h1 id="page-title">What do you want to learn?</h1>
            <p>Tell us about your goals and preferences. We’ll find courses and suggest study plans that fit.</p>
          </div>

          <ol className="steps" aria-label="Form progress">
            {STEPS.map((label, index) => (
              <li key={label} className={index === step ? 'active' : index < step ? 'complete' : ''}
                  aria-current={index === step ? 'step' : undefined}>
                <span className="step-number">{index < step ? '✓' : index + 1}</span>
                <span>{label}</span>
              </li>
            ))}
          </ol>

          <form className="panel form-panel" onSubmit={handleSubmit} noValidate aria-busy={loading}>
            <div className="step-caption">STEP {step + 1} OF {STEPS.length}</div>
            {step === 0 && (
              <>
                <h2>Describe your learning goals</h2>
                <p className="muted">Include subjects, skills or areas you would like to explore.</p>
                <label htmlFor="learning-goal">What would you like to study? <span className="required">*</span></label>
                <textarea id="learning-goal" value={form.learning_goal}
                  onChange={event => update('learning_goal', event.target.value)}
                  maxLength={MAX_LENGTH} rows={6} required aria-describedby="goal-count"
                  placeholder="For example, I want to learn more about machine learning, robotics and practical AI applications." />
                <div className="field-note" id="goal-count">{form.learning_goal.length} / {MAX_LENGTH} characters</div>
              </>
            )}
            {step === 1 && (
              <>
                <h2>Choose your study period</h2>
                <p className="muted">Select the period in which you would like to take courses.</p>
                <fieldset>
                  <legend>Study period <span className="required">*</span></legend>
                  <div className="period-grid">
                    {PERIODS.map(period => (
                      <label key={period} className={`choice ${form.periods.includes(period) ? 'selected' : ''}`}>
                        <input type="radio" name="study-period" checked={form.periods.includes(period)} onChange={() => selectPeriod(period)} />
                        <span>Period {period}</span>
                      </label>
                    ))}
                  </div>
                  <p className="hint">Select one period.</p>
                </fieldset>
              </>
            )}
            {step === 2 && (
              <>
                <h2>Tell us your preferences</h2>
                <p className="muted">Choose the limits and course requirements for your study plan.</p>
                <div className="preference-field">
                  <label htmlFor="max-total-credits">Max total credits <span className="optional">Optional</span></label>
                  <div className="credit-input">
                    <input id="max-total-credits" type="number" min="0" step="any" inputMode="decimal"
                      placeholder="e.g. 15" value={form.max_total_credits} disabled={loading}
                      aria-describedby="credits-hint"
                      onChange={event => update('max_total_credits', event.target.value)} />
                    <span>credits</span>
                  </div>
                  <p className="hint" id="credits-hint">Maximum combined credits for the selected period. Leave blank for no limit.</p>
                  <label className="choice requirement-choice">
                    <input type="checkbox" checked={form.max_total_credits !== '' && form.exact_credits}
                      disabled={loading || form.max_total_credits === ''}
                      onChange={event => update('exact_credits', event.target.checked)} />
                    <span>Exact credits <small>Require the plan to match the entered credit total.</small></span>
                  </label>
                </div>
                <fieldset className="preference-field" disabled={loading}>
                  <legend>Course language <span className="required">*</span></legend>
                  <div className="language-grid">
                    <label className={`choice ${englishRequired(form.course_level) ? 'disabled' : ''}`}>
                      <input type="radio" name="course-language" value="swedish" required
                        checked={form.course_language === 'swedish'}
                        disabled={englishRequired(form.course_level)}
                        onChange={() => update('course_language', 'swedish')} />
                      <span>Swedish</span>
                    </label>
                    <label className="choice">
                      <input type="radio" name="course-language" value="english" required
                        checked={form.course_language === 'english'} onChange={() => update('course_language', 'english')} />
                      <span>English</span>
                    </label>
                    <label className="choice">
                      <input type="radio" name="course-language" value="both" required
                        checked={form.course_language === 'both'} onChange={() => update('course_language', 'both')} />
                      <span>Both</span>
                    </label>
                  </div>
                </fieldset>
                <fieldset className="preference-field" disabled={loading}>
                  <legend>Course level</legend>
                  <div className="level-grid">
                    {COURSE_LEVELS.map(([value, label]) => (
                      <label key={value} className="choice">
                        <input type="radio" name="course-level" value={value}
                          checked={form.course_level === value} onChange={() => updateLevel(value)} />
                        <span>{label}</span>
                      </label>
                    ))}
                  </div>
                  <p className="hint">Choose Both to send no course-level restriction. Advanced and Both require English, because most advanced KTH courses are taught in English.</p>
                </fieldset>
                <div className="preference-field">
                  <label htmlFor="retrieval-method">Retrieval method</label>
                  <select id="retrieval-method" value={form.retrieval_method} disabled={loading}
                    onChange={event => update('retrieval_method', event.target.value as RetrievalMethod)}>
                    {METHODS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                  </select>
                </div>
                <fieldset className="preference-field" disabled={loading}>
                  <legend>Course requirements</legend>
                  <div className="requirement-grid">
                    <label className="choice requirement-choice">
                      <input type="checkbox" checked={form.no_exams}
                        onChange={event => update('no_exams', event.target.checked)} />
                      <span>No exams <small>Only recommend courses without exams.</small></span>
                    </label>
                    <label className="choice requirement-choice">
                      <input type="checkbox" checked={form.project_included}
                        onChange={event => update('project_included', event.target.checked)} />
                      <span>Project included <small>Only recommend courses that include a project.</small></span>
                    </label>
                  </div>
                </fieldset>
              </>
            )}
            {error && <p className="error" role="alert">{error}</p>}
            <div className="form-actions">
              {step > 0 ? <button type="button" className="button secondary" disabled={loading}
                onClick={() => { setStep(step - 1); setError('') }}>← Back</button> : <span />}
              <button type="submit" className="button primary" disabled={loading}>
                {loading ? 'Finding study plans…' : step === 2 ? 'Find study plans →' : 'Continue →'}
              </button>
            </div>
            {loading && <p className="loading-note" role="status">Generating course recommendations based on your preferences.</p>}
          </form>
        </section>
      ) : (
        <section className="results-view" aria-labelledby="results-title">
          <div className="results-header">
            <div className="intro">
              <p className="eyebrow">Your recommendations</p>
              <h1 id="results-title">Your study plans</h1>
              <p>{result.plans.length ? `${result.plans.length} ranked ${result.plans.length === 1 ? 'plan' : 'plans'} based on your learning goals and preferences.` : 'No matching study plans were found. Try adjusting your requirements.'}</p>
            </div>
            <button type="button" className="button secondary" onClick={newRequest} disabled={feedbackLoading || loading}>+ New request</button>
          </div>
          {submitted && (
            <div className="form-actions">
              <span className="muted">Current results: {methodLabel(submitted.method)}</span>
              <button type="button" className="button primary" disabled={loading || feedbackLoading}
                onClick={() => void runInference({ ...submitted, method: submitted.method === 'keyword' ? 'semantic' : 'keyword' })}>
                {loading ? 'Running…' : `Run with ${submitted.method === 'keyword' ? 'semantic' : 'keyword'} search`}
              </button>
            </div>
          )}
          {error && <p className="error" role="alert">{error}</p>}
          <div className="plan-list" aria-busy={loading}>
            {result.plans.map(plan => {
              const hasCredits = plan.courses.length > 0 && plan.courses.every(course => Number.isFinite(course.credits))
              const total = hasCredits ? plan.courses.reduce((sum, course) => sum + (course.credits ?? 0), 0) : null
              return (
                <article className="panel plan" key={plan.rank}>
                  <div className="plan-heading">
                    <span className={`rank ${plan.rank === 1 ? 'top-rank' : ''}`}>#{plan.rank}</span>
                    <div className="plan-title"><h2>{plan.title}</h2><p className="muted">{plan.courses.length} {plan.courses.length === 1 ? 'course' : 'courses'}{total !== null ? ` · ${total} credits` : ''}</p></div>
                    {plan.rank === 1 && <span className="best-match">Top recommendation</span>}
                  </div>
                  <p className="explanation">{plan.explanation}</p>
                  <h3>Suggested courses</h3>
                  {plan.courses.length ? <ul className="course-list">
                    {plan.courses.map((course, index) => (
                      <li key={`${course.code}-${index}`}>
                        <div><span className="course-code">{course.code}</span>
                          <a href={safeUrl(course.url)} target="_blank" rel="noopener noreferrer">{course.name} ↗</a></div>
                        <div className="course-meta">
                          {course.credits != null && <span>{course.credits} credits</span>}
                          {course.periods && course.periods.length > 0 && <span>Period {course.periods.join(', ')}</span>}
                          {course.course_level && <span>{course.course_level}</span>}
                          {course.course_language && <span>{course.course_language}</span>}
                          {course.no_exams === true && <span>No exams</span>}
                          {course.project_included === true && <span>Project included</span>}
                        </div>
                      </li>
                    ))}
                  </ul> : <p className="muted">No courses listed for this plan.</p>}
                </article>
              )
            })}
          </div>
          {result.plans.length > 0 && (
            <section className="panel feedback-panel" aria-labelledby="feedback-title">
              {!result.query_id ? (
                <div><h2 id="feedback-title">Feedback unavailable</h2><p className="muted">The search API did not return a query ID. Feedback cannot be linked to this recommendation.</p></div>
              ) : feedbackSent ? (
                <div className="feedback-success" role="status"><span aria-hidden="true">✓</span><div><h2 id="feedback-title">Feedback sent</h2><p>Thank you for helping us improve course recommendations.</p></div></div>
              ) : (
                <form onSubmit={sendFeedback} aria-busy={feedbackLoading}>
                  <h2 id="feedback-title">Were these recommendations helpful?</h2>
                  <p className="muted">Your feedback helps us improve future study plans.</p>
                  <fieldset>
                    <legend className="sr-only">Rate this response</legend>
                    <div className="rating-options">
                      {RATINGS.map(([value, label]) => (
                        <label key={value} className={`choice ${feedback === value ? 'selected' : ''}`}>
                          <input type="radio" name="rating" value={value} checked={feedback === value} disabled={feedbackLoading || loading}
                            onChange={() => { setFeedback(value); setFeedbackError('') }} />
                          <span>{label}</span>
                        </label>
                      ))}
                    </div>
                  </fieldset>
                  {feedbackError && <p className="error" role="alert">{feedbackError}</p>}
                  <button className="button primary" disabled={!feedback || feedbackLoading || loading} type="submit">{feedbackLoading ? 'Sending…' : 'Send feedback'}</button>
                </form>
              )}
            </section>
          )}
        </section>
      )}
      <footer>Course Planner · AI-assisted recommendations. Verify course details and eligibility before applying.</footer>
    </main>
  )
}

export default App

type MetricSummary = { min: number | null; max: number | null; mean: number | null; std: number | null }
type ScoreSummary = { min: number | null; max: number | null; mean: number | null }
type PlanScoreStats = { min: ScoreSummary; max: ScoreSummary; mean: ScoreSummary }

interface EvalEntry {
  id: number
  created_at: string
  retrieval_method: string
  cvr: number | null
  llm_relevance_score: number | null
  user_feedback: number | string | null
  plan_scores: number[]
  plan_score_min: number | null
  plan_score_max: number | null
  plan_score_mean: number | null
}

interface EvalResponse {
  status: 'success'
  data: EvalEntry[]
  count: number
  cvr: MetricSummary
  llm_relevance_score: MetricSummary
  user_feedback: MetricSummary
  plan_score_stats: PlanScoreStats
}

const PLAN_SCORE_ROWS = [
  ['min', 'Entry minimum', 'min'],
  ['max', 'Entry maximum', 'max'],
  ['mean', 'Entry mean', 'mean'],
] as const
const PLAN_SCORE_COLS = [
  ['min', 'Min across entries'],
  ['max', 'Max across entries'],
  ['mean', 'Mean across entries'],
] as const

const METRICS = [
  ['cvr', 'CVR'],
  ['llm_relevance_score', 'LLM relevance score'],
  ['user_feedback', 'User feedback'],
] as const
const STATS = [
  ['min', 'Min'],
  ['max', 'Max'],
  ['mean', 'Mean'],
  ['std', 'Std. dev.'],
] as const
const PAGE_SIZE = 20

function nullableNumber(value: unknown): value is number | null {
  return value === null || (typeof value === 'number' && Number.isFinite(value))
}

function validEvalEntry(value: unknown): value is EvalEntry {
  return isRecord(value) && typeof value.id === 'number' && Number.isInteger(value.id)
    && typeof value.created_at === 'string' && typeof value.retrieval_method === 'string'
    && nullableNumber(value.cvr) && nullableNumber(value.llm_relevance_score)
    && (nullableNumber(value.user_feedback) || typeof value.user_feedback === 'string')
    && Array.isArray(value.plan_scores) && value.plan_scores.every(score => typeof score === 'number' && Number.isFinite(score))
    && nullableNumber(value.plan_score_min) && nullableNumber(value.plan_score_max) && nullableNumber(value.plan_score_mean)
}

function validSummary(value: unknown): value is MetricSummary {
  return isRecord(value) && STATS.every(([key]) => nullableNumber(value[key]))
}

function validScoreSummary(value: unknown): value is ScoreSummary {
  return isRecord(value) && nullableNumber(value.min) && nullableNumber(value.max) && nullableNumber(value.mean)
}

function validPlanScoreStats(value: unknown): value is PlanScoreStats {
  return isRecord(value) && validScoreSummary(value.min) && validScoreSummary(value.max) && validScoreSummary(value.mean)
}

function validEvalResponse(value: unknown): value is EvalResponse {
  return isRecord(value) && value.status === 'success'
    && Array.isArray(value.data) && value.data.every(validEvalEntry)
    && typeof value.count === 'number' && Number.isInteger(value.count) && value.count >= 0
    && METRICS.every(([key]) => validSummary(value[key]))
    && validPlanScoreStats(value.plan_score_stats)
}

function formatMetric(value: number | string | null): string {
  if (value === null) return '—'
  if (typeof value === 'string') return value
  if (value !== 0 && Math.abs(value) < 0.0001) return value.toExponential(2)
  return value.toLocaleString('en-US', { maximumFractionDigits: 4, useGrouping: false })
}

function PlanScoreStatsTable({ stats }: { stats: PlanScoreStats }) {
  return (
    <section className="panel plan-score-panel" aria-labelledby="plan-score-title">
      <h2 id="plan-score-title">Plan score summary</h2>
      <p className="muted">Each entry’s plan scores are reduced to a minimum, maximum, and mean. The table then takes the min, max, and mean of those values across the fetched entries.</p>
      <div className="table-scroll" tabIndex={0} role="region" aria-label="Plan score combination table">
        <table className="eval-table plan-score-table">
          <thead>
            <tr>
              <th scope="col">Per-entry statistic</th>
              {PLAN_SCORE_COLS.map(([col, label]) => <th key={col} scope="col">{label}</th>)}
            </tr>
          </thead>
          <tbody>
            {PLAN_SCORE_ROWS.map(([row, label, short]) => (
              <tr key={row}>
                <th scope="row">{label}</th>
                {PLAN_SCORE_COLS.map(([col]) => (
                  <td key={col} title={`${short}-${col}`}>{formatMetric(stats[row][col])}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}

function MetricChart({ result }: { result: EvalResponse }) {
  // All three groups use the same zero-based scale, including negative values if present.
  const values = METRICS.flatMap(([key]) => STATS.map(([stat]) => result[key][stat]))
    .filter((value): value is number => value !== null)
  const low = Math.min(0, ...values)
  const high = Math.max(0, ...values)
  const upper = high === low ? 1 : high
  const range = upper - low
  const zero = ((0 - low) / range) * 100

  return (
    <section className="panel chart-panel" aria-labelledby="chart-title">
      <h2 id="chart-title">Metric summary</h2>
      <p className="muted">Statistics returned by the API for the selected entries. All charts share the same scale.</p>
      <div className="metric-charts">
        {METRICS.map(([key, title]) => {
          const missing = result[key].min === null && result[key].max === null
          return (
            <div className="metric-chart" key={key}>
              <h3>{title}</h3>
              <div className="chart-body">
                <div className="axis" aria-hidden="true">
                  {[0, 1, 2, 3, 4].map(tick => (
                    <span key={tick} style={{ top: tick * 25 + '%' }}>{formatMetric(upper - range * tick / 4)}</span>
                  ))}
                </div>
                <div className="chart-columns">
                  {STATS.map(([stat, label]) => {
                    const value = result[key][stat]
                    const height = value === null ? 0 : (Math.abs(value) / range) * 100
                    const bottom = value !== null && value < 0 ? zero - height : zero
                    return (
                      <div className="chart-column" key={stat}>
                        <div className="bar-track" aria-hidden="true">
                          <span className="zero-line" style={{ bottom: zero + '%' }} />
                          {value !== null && <span className={'chart-bar bar-' + stat} style={{ bottom: bottom + '%', height: height + '%' }} />}
                        </div>
                        <span className="stat-label">{label}</span>
                        <strong className="stat-value" title={value === null ? 'Not available' : String(value)}>{formatMetric(value)}</strong>
                      </div>
                    )
                  })}
                </div>
              </div>
              {missing && <p className="hint">No minimum or maximum reported. Mean and standard deviation are displayed as returned by the API.</p>}
            </div>
          )
        })}
      </div>
    </section>
  )
}

function EvaluationPage() {
  const [amount, setAmount] = useState('100')
  const [method, setMethod] = useState<EvalMethod>('any')
  const [request, setRequest] = useState<{ amount: number; method: EvalMethod }>({ amount: 100, method: 'any' })
  const [result, setResult] = useState<EvalResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [filterError, setFilterError] = useState('')
  const [page, setPage] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    async function load() {
      setLoading(true)
      setError('')
      setResult(null)
      setPage(0)
      const params = new URLSearchParams({ amount: String(request.amount), retrieval_method: request.method })
      try {
        const response = await fetch(EVAL_URL + '?' + params.toString(), { method: 'GET', signal: controller.signal })
        if (!response.ok) throw new Error('Evaluation request failed (HTTP ' + response.status + ').')
        const data: unknown = await response.json()
        if (!validEvalResponse(data)) throw new Error('The evaluation service returned an invalid response format.')
        if (!controller.signal.aborted) setResult(data)
      } catch (err) {
        if (!controller.signal.aborted) setError(err instanceof TypeError
          ? 'Could not reach the evaluation service. Check that it is running and allows requests from this site.'
          : err instanceof Error ? err.message : 'Could not fetch evaluation entries.')
      } finally {
        if (!controller.signal.aborted) setLoading(false)
      }
    }
    void load()
    return () => controller.abort()
  }, [request])

  function submitFilters(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const parsed = Number(amount)
    if (!Number.isSafeInteger(parsed) || parsed < 1) {
      setFilterError('Enter a positive whole number of entries.')
      return
    }
    setFilterError('')
    setRequest({ amount: parsed, method })
  }

  const total = result?.data.length ?? 0
  const pageCount = Math.max(1, Math.ceil(total / PAGE_SIZE))
  const rows = result?.data.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE) ?? []

  return (
    <section className="evaluation-view" aria-labelledby="eval-title">
      <div className="intro">
        <h1 id="eval-title">Retrieval evaluation</h1>
        <p>Inspect recorded queries and compare their evaluation metrics.</p>
      </div>
      <form className="panel eval-filters" onSubmit={submitFilters} noValidate aria-busy={loading}>
        <div className="inline-form">
          <div>
            <label htmlFor="eval-amount">Number of entries</label>
            <input id="eval-amount" type="number" step="1" min="1" value={amount} disabled={loading}
              onChange={event => { setAmount(event.target.value); setFilterError('') }} />
          </div>
          <div>
            <label htmlFor="eval-method">Retrieval method</label>
            <select id="eval-method" value={method} disabled={loading} onChange={event => setMethod(event.target.value as EvalMethod)}>
              <option value="any">Any method</option>
              {EVAL_METHODS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
            </select>
          </div>
          <button type="submit" className="button primary" disabled={loading}>{loading ? 'Loading…' : 'Fetch entries'}</button>
        </div>
        {filterError && <p className="error" role="alert">{filterError}</p>}
        {error && <p className="error" role="alert">{error}</p>}
      </form>
      {loading && <p className="loading-note" role="status">Loading evaluation entries…</p>}
      {result && (
        <>
          <MetricChart result={result} />
          <PlanScoreStatsTable stats={result.plan_score_stats} />
          <section className="panel entries-panel" aria-labelledby="entry-title">
            <div className="entries-heading">
              <h2 id="entry-title">Evaluation entries</h2>
              <span className="muted">{request.method === 'any' ? 'Any method' : methodLabel(request.method)} · {total} {total === 1 ? 'entry' : 'entries'}{result.count !== total ? ' · API count: ' + result.count : ''}</span>
            </div>
            {total === 0 ? <p className="muted">No entries match the selected filters.</p> : (
              <>
                <div className="table-scroll" tabIndex={0} role="region" aria-label="Evaluation entries table">
                  <table className="eval-table">
                    <thead><tr>
                      <th scope="col">ID</th><th scope="col">Created at</th><th scope="col">Retrieval method</th>
                      <th scope="col">CVR</th><th scope="col">LLM relevance</th><th scope="col">User feedback</th>
                      <th scope="col">Plan min</th><th scope="col">Plan max</th><th scope="col">Plan mean</th>
                    </tr></thead>
                    <tbody>
                      {rows.map(entry => (
                        <tr key={entry.id}>
                          <td>{entry.id}</td>
                          <td>{entry.created_at.replace('T', ' ')}</td>
                          <td>{entry.retrieval_method}</td>
                          <td>{formatMetric(entry.cvr)}</td>
                          <td>{formatMetric(entry.llm_relevance_score)}</td>
                          <td>{formatMetric(entry.user_feedback)}</td>
                          <td>{formatMetric(entry.plan_score_min)}</td>
                          <td>{formatMetric(entry.plan_score_max)}</td>
                          <td>{formatMetric(entry.plan_score_mean)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="pagination">
                  <span role="status">Showing {page * PAGE_SIZE + 1}–{Math.min((page + 1) * PAGE_SIZE, total)} of {total}</span>
                  <div className="page-controls">
                    <button className="button secondary" type="button" disabled={page === 0} onClick={() => setPage(p => p - 1)}>Previous</button>
                    <span>Page {page + 1} / {pageCount}</span>
                    <button className="button secondary" type="button" disabled={page >= pageCount - 1} onClick={() => setPage(p => p + 1)}>Next</button>
                  </div>
                </div>
              </>
            )}
          </section>
        </>
      )}
    </section>
  )
}


interface StatusResponse {
  evaluation_api: boolean
  database_status: boolean
  gemini_status: boolean
}

const SERVICES = [
  { key: 'evaluation_api', label: 'Evaluation API', positive: 'Available', negative: 'Unavailable' },
  { key: 'database_status', label: 'Database', positive: 'Accessible', negative: 'Inaccessible' },
  { key: 'gemini_status', label: 'Gemini', positive: 'Enabled', negative: 'Disabled' },
] as const

function validStatusResponse(value: unknown): value is StatusResponse {
  return isRecord(value) && SERVICES.every(({ key }) => typeof value[key] === 'boolean')
}

function StatusPage() {
  const [result, setResult] = useState<StatusResponse | null>(null)
  const [searchAvailable, setSearchAvailable] = useState<boolean | null>(null)
  const [evaluationLoading, setEvaluationLoading] = useState(true)
  const [searchLoading, setSearchLoading] = useState(true)
  const [error, setError] = useState('')
  const [searchError, setSearchError] = useState('')
  const [refresh, setRefresh] = useState(0)
  const loading = evaluationLoading || searchLoading

  useEffect(() => {
    const controller = new AbortController()
    let active = true
    let timedOut = false
    const timeout = window.setTimeout(() => {
      timedOut = true
      controller.abort()
    }, 10000)

    setEvaluationLoading(true)
    setSearchLoading(true)
    setError('')
    setSearchError('')
    setResult(null)
    setSearchAvailable(null)

    async function loadEvaluationStatus() {
      try {
        const response = await fetch(STATUS_URL, {
          method: 'GET',
          signal: controller.signal,
          cache: 'no-store',
        })
        if (!response.ok) throw new Error('Status request failed (HTTP ' + response.status + ').')
        const data: unknown = await response.json()
        if (!validStatusResponse(data)) throw new Error('The server returned an invalid status response.')
        if (active) setResult(data)
      } catch (err) {
        if (active) setError(timedOut ? 'The evaluation status request timed out. Please try again.'
          : err instanceof TypeError ? 'Could not reach the evaluation API.'
          : err instanceof Error ? err.message : 'Could not fetch system status.')
      } finally {
        if (active) setEvaluationLoading(false)
      }
    }

    async function loadSearchStatus() {
      try {
        const response = await fetch(SEARCH_HEALTH_URL, {
          method: 'GET',
          signal: controller.signal,
          cache: 'no-store',
        })
        if (!response.ok) throw new Error('Search API health request failed (HTTP ' + response.status + ').')
        const data: unknown = await response.json()
        if (!isRecord(data) || typeof data.status !== 'string') {
          throw new Error('The Search API returned an invalid health response.')
        }
        if (active) setSearchAvailable(data.status === 'ok')
      } catch (err) {
        if (active) {
          setSearchAvailable(false)
          setSearchError(timedOut ? 'The Search API health request timed out.'
            : err instanceof TypeError ? 'Could not reach the Search API.'
            : err instanceof Error ? err.message : 'Could not check Search API health.')
        }
      } finally {
        if (active) setSearchLoading(false)
      }
    }

    // Run independently so one unavailable service cannot hide the other one's status.
    void Promise.allSettled([loadEvaluationStatus(), loadSearchStatus()])
      .then(() => window.clearTimeout(timeout))
    return () => {
      active = false
      window.clearTimeout(timeout)
      controller.abort()
    }
  }, [refresh])

  const rows = [
    { key: 'search_api', label: 'Search API', positive: 'Available', negative: 'Unavailable',
      state: searchAvailable, checking: searchLoading },
    ...SERVICES.map(service => ({ ...service, state: result?.[service.key], checking: evaluationLoading })),
  ]

  return (
    <section className="status-view" aria-labelledby="status-title">
      <div className="intro">
        <h1 id="status-title">System status</h1>
      </div>
      <section className="panel" aria-busy={loading}>
        <div className="status-heading">
          <h2>Service status</h2>
          <button type="button" className="button secondary" disabled={loading}
            onClick={() => setRefresh(previous => previous + 1)}>
            {loading ? 'Checking…' : 'Refresh'}
          </button>
        </div>
        <div className="table-scroll">
          <table className="eval-table status-table">
            <thead>
              <tr><th scope="col">Service</th><th scope="col">Status</th></tr>
            </thead>
            <tbody>
              {rows.map(({ key, label, positive, negative, state, checking }) => {
                return (
                  <tr key={key}>
                    <th scope="row">{label}</th>
                    <td>
                      <span className={'status-badge ' + (state === true ? 'status-up' : state === false ? 'status-down' : 'status-unknown')}>
                        <span className="status-dot" aria-hidden="true" />
                        {checking ? 'Checking…' : state === true ? positive : state === false ? negative : 'Unknown'}
                      </span>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        {error && <p className="error" role="alert">{error}</p>}
        {searchError && <p className="error" role="alert">{searchError}</p>}
      </section>
    </section>
  )
}
