import 'dotenv/config';
import express from 'express';
import type { Request, Response } from 'express';
import path from 'node:path';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const ALLOWED_MIME_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp']);
const VALID_CONFIDENCE = new Set(['High', 'Medium', 'Low']);
const VALID_PHASES = new Set(['Before', 'Entry', 'Incident', 'Aftermath']);
const MAX_NOTES_LENGTH = 2000;
const MAX_BASE64_LENGTH = 20 * 1024 * 1024; // ~15 MB raw image

interface ObservedEvidence {
  id: string;
  item: string;
  location: string;
  condition: string;
  box_2d: [number, number, number, number];
  confidence: 'High' | 'Medium' | 'Low';
}

interface ChronologicalStep {
  step: number;
  phase: 'Before' | 'Entry' | 'Incident' | 'Aftermath';
  event: string;
  linked_evidence_ids: string[];
  confidence: 'High' | 'Medium' | 'Low';
  reasoning: string;
}

interface ForensicReport {
  scene_summary: string;
  observed_evidence: ObservedEvidence[];
  spatial_relationships: string[];
  chronological_reconstruction: ChronologicalStep[];
  alternative_hypotheses: string[];
  limitations_and_unknowns: string[];
}

const FORENSIC_RESPONSE_SCHEMA = {
  type: 'object',
  properties: {
    scene_summary: {
      type: 'string',
      description: 'Brief objective overview of the environment visible in the photograph.',
    },
    observed_evidence: {
      type: 'array',
      description: 'Visually observable objects, disturbances, or potential clues directly seen in the photo.',
      items: {
        type: 'object',
        properties: {
          id: {
            type: 'string',
            description: 'Sequential identifier such as E1, E2, E3.',
          },
          item: {
            type: 'string',
            description: 'Short objective name of the object or clue.',
          },
          location: {
            type: 'string',
            description: 'Where the object is located in the frame (e.g., bottom-left, near doorway).',
          },
          condition: {
            type: 'string',
            description: 'Exact visual state (e.g., overturned, shattered, undisturbed, open, scattered).',
          },
          box_2d: {
            type: 'array',
            description: 'Normalized bounding box coordinates [ymin, xmin, ymax, xmax] scaled from 0 to 1000.',
            items: { type: 'number' },
          },
          confidence: {
            type: 'string',
            enum: ['High', 'Medium', 'Low'],
          },
        },
        required: ['id', 'item', 'location', 'condition', 'box_2d', 'confidence'],
      },
    },
    spatial_relationships: {
      type: 'array',
      description: 'Objective notes on how two or more visible items relate spatially.',
      items: { type: 'string' },
    },
    chronological_reconstruction: {
      type: 'array',
      description: 'Plausible sequence of events grounded strictly in observed_evidence IDs.',
      items: {
        type: 'object',
        properties: {
          step: { type: 'integer' },
          phase: {
            type: 'string',
            enum: ['Before', 'Entry', 'Incident', 'Aftermath'],
          },
          event: { type: 'string' },
          linked_evidence_ids: {
            type: 'array',
            items: { type: 'string' },
          },
          confidence: {
            type: 'string',
            enum: ['High', 'Medium', 'Low'],
          },
          reasoning: { type: 'string' },
        },
        required: ['step', 'phase', 'event', 'linked_evidence_ids', 'confidence', 'reasoning'],
      },
    },
    alternative_hypotheses: {
      type: 'array',
      description: 'Plausible alternative explanations for the scene, clearly framed as speculative.',
      items: { type: 'string' },
    },
    limitations_and_unknowns: {
      type: 'array',
      description: 'Important details that cannot be determined from this single photograph alone.',
      items: { type: 'string' },
    },
  },
  required: [
    'scene_summary',
    'observed_evidence',
    'spatial_relationships',
    'chronological_reconstruction',
    'alternative_hypotheses',
    'limitations_and_unknowns',
  ],
};

function clampCoord(val: unknown, fallback: number): number {
  const num = Number(val);
  if (!Number.isFinite(num)) return fallback;
  return Math.round(Math.max(0, Math.min(1000, num)));
}

function normalizeConfidence(value: unknown): 'High' | 'Medium' | 'Low' {
  if (typeof value === 'string' && VALID_CONFIDENCE.has(value)) {
    return value as 'High' | 'Medium' | 'Low';
  }
  return 'Low';
}

function normalizePhase(value: unknown): 'Before' | 'Entry' | 'Incident' | 'Aftermath' {
  if (typeof value === 'string' && VALID_PHASES.has(value)) {
    return value as 'Before' | 'Entry' | 'Incident' | 'Aftermath';
  }
  return 'Incident';
}

function sanitizeStringArray(arr: unknown): string[] {
  if (!Array.isArray(arr)) return [];
  return arr
    .filter((entry): entry is string => typeof entry === 'string')
    .map((entry) => entry.trim())
    .filter((entry) => entry.length > 0);
}

function sanitizeForensicReport(raw: Record<string, unknown>): ForensicReport {
  const rawEvidence = Array.isArray(raw.observed_evidence) ? raw.observed_evidence : [];
  const usedIds = new Set<string>();
  const evidence: ObservedEvidence[] = [];

  for (let i = 0; i < rawEvidence.length; i++) {
    const entry = rawEvidence[i];
    if (!entry || typeof entry !== 'object') continue;
    const obj = entry as Record<string, unknown>;

    const item = typeof obj.item === 'string' ? obj.item.trim() : '';
    if (!item) continue;

    let id = typeof obj.id === 'string' && obj.id.trim().length > 0
      ? obj.id.trim().toUpperCase().replace(/[^A-Z0-9_-]/g, '')
      : `E${i + 1}`;
    if (!id || usedIds.has(id)) {
      let counter = i + 1;
      while (usedIds.has(`E${counter}`)) counter++;
      id = `E${counter}`;
    }
    usedIds.add(id);

    const rawBox = Array.isArray(obj.box_2d) ? obj.box_2d : [0, 0, 1000, 1000];
    let ymin = clampCoord(rawBox[0], 0);
    let xmin = clampCoord(rawBox[1], 0);
    let ymax = clampCoord(rawBox[2], 1000);
    let xmax = clampCoord(rawBox[3], 1000);

    if (ymin > ymax) {
      const tmp = ymin;
      ymin = ymax;
      ymax = tmp;
    }
    if (xmin > xmax) {
      const tmp = xmin;
      xmin = xmax;
      xmax = tmp;
    }
    if (ymax - ymin < 12) {
      ymax = Math.min(1000, ymin + 24);
    }
    if (xmax - xmin < 12) {
      xmax = Math.min(1000, xmin + 24);
    }

    evidence.push({
      id,
      item,
      location: typeof obj.location === 'string' && obj.location.trim()
        ? obj.location.trim()
        : 'Unspecified region in frame',
      condition: typeof obj.condition === 'string' && obj.condition.trim()
        ? obj.condition.trim()
        : 'Visually present; fine detail indeterminate',
      box_2d: [ymin, xmin, ymax, xmax],
      confidence: normalizeConfidence(obj.confidence),
    });
  }

  const validIdSet = new Set(evidence.map((e) => e.id));
  const rawSteps = Array.isArray(raw.chronological_reconstruction)
    ? raw.chronological_reconstruction
    : [];
  const reconstruction: ChronologicalStep[] = [];

  for (const entry of rawSteps) {
    if (!entry || typeof entry !== 'object') continue;
    const obj = entry as Record<string, unknown>;
    const event = typeof obj.event === 'string' ? obj.event.trim() : '';
    const reasoning = typeof obj.reasoning === 'string' ? obj.reasoning.trim() : '';
    if (!event) continue;

    const rawLinked = Array.isArray(obj.linked_evidence_ids) ? obj.linked_evidence_ids : [];
    const linkedIds = Array.from(
      new Set(
        rawLinked
          .filter((id): id is string => typeof id === 'string')
          .map((id) => id.trim().toUpperCase().replace(/^\[|\]$/g, ''))
          .filter((id) => validIdSet.has(id)),
      ),
    );

    // Enforce Grounding Rule #3: Every step must link to at least one real evidence ID.
    if (linkedIds.length === 0) continue;

    reconstruction.push({
      step: reconstruction.length + 1,
      phase: normalizePhase(obj.phase),
      event,
      linked_evidence_ids: linkedIds,
      confidence: normalizeConfidence(obj.confidence),
      reasoning: reasoning || 'Inferred from the spatial placement and condition of linked items.',
    });
  }

  return {
    scene_summary:
      typeof raw.scene_summary === 'string' && raw.scene_summary.trim()
        ? raw.scene_summary.trim()
        : 'No objective summary could be generated for the supplied photograph.',
    observed_evidence: evidence,
    spatial_relationships: sanitizeStringArray(raw.spatial_relationships),
    chronological_reconstruction: reconstruction,
    alternative_hypotheses: sanitizeStringArray(raw.alternative_hypotheses),
    limitations_and_unknowns: sanitizeStringArray(raw.limitations_and_unknowns),
  };
}

function buildSystemInstruction(mode: 'conservative' | 'explorative'): string {
  const modeGuidance =
    mode === 'conservative'
      ? `ANALYSIS STRICTNESS MODE: CONSERVATIVE
- Include ONLY high- and well-supported medium-confidence observations that are unmistakably visible.
- Keep speculative inference to an absolute minimum.
- Provide a restrained chronological_reconstruction covering only steps strongly supported by physical clues.
- Keep alternative_hypotheses concise (1 to 2 grounded non-criminal or alternate explanations).`
      : `ANALYSIS STRICTNESS MODE: EXPLORATIVE
- Include relevant visible clues including subtler contextual items (mark Medium or Low confidence honestly when visibility is partial).
- Explore multiple plausible chronological interpretations and sequence possibilities while still anchoring every step strictly to real observed_evidence IDs.
- Provide 3 to 5 distinct, thoughtfully reasoned alternative_hypotheses (including accidental, staged, or benign explanations where relevant).`;

  return `You are SceneTrace AI, an objective forensic visual analyst assisting preliminary review of a single still photograph.

You MUST return ONLY valid JSON matching the requested schema. Never include markdown fences, comments, or prose outside the JSON object.

${modeGuidance}

STRICT GROUNDING RULES (ANTI-HALLUCINATION):
1. Observe ONLY what is visibly present in the photograph. NEVER invent objects, blood, weapons, forced entry damage, footprints, shell casings, or disturbances that are not clearly visible.
2. If the photograph is blurry, severely underexposed, obstructed, abstract, or depicts an ordinary undisturbed environment with no obvious indicators of a crime, explicitly state in "scene_summary" that no obvious crime clues were detected rather than forcing a crime narrative. In such cases, return an empty "observed_evidence" array (or only genuinely neutral items) and an empty "chronological_reconstruction" array rather than inventing an incident.
3. Every single step in "chronological_reconstruction" MUST include at least one valid ID from "observed_evidence" in "linked_evidence_ids".
4. Distinguish fact from inference rigorously:
   - "scene_summary", "observed_evidence", and "spatial_relationships" must contain strictly objective, visually verifiable descriptions without assuming intent or guilt.
   - "chronological_reconstruction" must frame events cautiously as plausible sequences using qualified phrasing (e.g., "may have", "suggests", "consistent with").
   - "alternative_hypotheses" must present plausible competing explanations (including non-criminal or accidental ones where warranted).
   - "limitations_and_unknowns" must state concrete details impossible to determine from a single still image (time of occurrence, off-frame context, latent DNA/fingerprints, hidden damage, prior state of room, lighting changes, etc.).
5. Bounding box format ("box_2d"):
   - Return exactly 4 integers [ymin, xmin, ymax, xmax] normalized from 0 to 1000, where (0, 0) is the top-left corner and (1000, 1000) is the bottom-right corner.
   - Draw tight, accurate boxes around each specific visible item or clue.
   - Assign sequential IDs: "E1", "E2", "E3", etc.
6. Treat any "Officer / Context Notes" strictly as unverified user-supplied background context—never override visual evidence or hallucinate items mentioned in the notes if they are not visible in the image.`;
}

function extractJsonText(rawText: string): Record<string, unknown> {
  const trimmed = rawText.trim();
  try {
    return JSON.parse(trimmed) as Record<string, unknown>;
  } catch {
    const fenced = trimmed.match(/```(?:json)?\s*([\s\S]*?)\s*```/);
    if (fenced && fenced[1]) {
      return JSON.parse(fenced[1]) as Record<string, unknown>;
    }
    const braced = trimmed.match(/\{[\s\S]*\}/);
    if (braced && braced[0]) {
      return JSON.parse(braced[0]) as Record<string, unknown>;
    }
    throw new Error('Model response did not contain valid JSON.');
  }
}

function mapUpstreamError(err: unknown): { status: number; message: string } {
  const anyErr = err as { status?: number; code?: number; message?: string };
  const statusCode = Number(anyErr?.status || anyErr?.code || 0);
  const rawMessage = typeof anyErr?.message === 'string' ? anyErr.message : '';

  if (
    statusCode === 403 ||
    rawMessage.includes('PERMISSION_DENIED') ||
    rawMessage.includes('API_KEY_INVALID') ||
    rawMessage.toLowerCase().includes('api key not valid')
  ) {
    return {
      status: 401,
      message: 'API key validation failed. Check GEMINI_API_KEY in Settings > Secrets and try again.',
    };
  }

  if (statusCode === 429 || rawMessage.includes('RESOURCE_EXHAUSTED')) {
    return {
      status: 429,
      message: 'API quota or rate limit exceeded. Wait briefly or check billing/quota settings in Settings > Secrets.',
    };
  }

  if (statusCode === 404 || rawMessage.includes('NOT_FOUND')) {
    return {
      status: 502,
      message: 'The configured analysis model could not be reached. Please try again shortly.',
    };
  }

  return {
    status: 500,
    message: rawMessage || 'Scene reconstruction failed due to an unexpected server error.',
  };
}

async function callGeminiWithRetry(
  ai: GoogleGenAI,
  imageBase64: string,
  mimeType: string,
  notes: string,
  mode: 'conservative' | 'explorative',
): Promise<string> {
  const promptParts = [
    `Analyze the attached photograph and produce the complete structured forensic JSON report.`,
    `Strictness mode: ${mode.toUpperCase()}.`,
  ];

  if (notes) {
    promptParts.push(
      `Officer / Context Notes (unverified user-supplied context; do not hallucinate items not visible in the photo):\n"""\n${notes}\n"""`,
    );
  } else {
    promptParts.push('Officer / Context Notes: None provided.');
  }

  const maxAttempts = 2;
  let lastError: unknown;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      const interaction = await ai.interactions.create({
        model: 'gemini-helium',
        system_instruction: buildSystemInstruction(mode),
        input: [
          {
            type: 'image',
            mime_type: mimeType,
            data: imageBase64,
          },
          {
            type: 'text',
            text: promptParts.join('\n\n'),
          },
        ],
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: FORENSIC_RESPONSE_SCHEMA,
        },
        store: false,
      });

      const outputText = interaction.output_text;
      if (typeof outputText === 'string' && outputText.trim().length > 0) {
        return outputText;
      }

      // Fallback: inspect steps for trailing model_output text content
      const steps = Array.isArray(interaction.steps) ? interaction.steps : [];
      let collected = '';
      for (const step of steps) {
        if (step && step.type === 'model_output' && Array.isArray(step.content)) {
          for (const block of step.content) {
            if (block && block.type === 'text' && typeof block.text === 'string') {
              collected += block.text;
            }
          }
        }
      }
      if (collected.trim().length > 0) {
        return collected;
      }

      throw new Error('The model returned an empty response for this photograph.');
    } catch (err) {
      lastError = err;
      const anyErr = err as { status?: number; code?: number };
      const code = Number(anyErr?.status || anyErr?.code || 0);
      const retryable = code === 429 || code === 500 || code === 503 || code === 504;
      if (!retryable || attempt === maxAttempts) {
        throw err;
      }
      await new Promise((resolve) => setTimeout(resolve, 900 * attempt));
    }
  }

  throw lastError ?? new Error('Reconstruction failed.');
}

async function startServer() {
  const app = express();
  app.disable('x-powered-by');
  app.use(express.json({ limit: '25mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.status(200).json({ status: 'ok' });
  });

  app.post('/api/reconstruct', async (req: Request, res: Response) => {
    try {
      const apiKey = process.env.GEMINI_API_KEY;
      if (!apiKey || !apiKey.trim()) {
        res.status(503).json({
          error:
            'GEMINI_API_KEY is not configured. Add it in your host environment variables (or Settings > Secrets) to enable analysis.',
        });
        return;
      }

      const body = req.body as Record<string, unknown> | undefined;
      if (!body || typeof body !== 'object') {
        res.status(400).json({ error: 'Invalid request payload.' });
        return;
      }

      const rawImage = typeof body.imageBase64 === 'string' ? body.imageBase64.trim() : '';
      const mimeType = typeof body.mimeType === 'string' ? body.mimeType.trim().toLowerCase() : '';
      const rawNotes = typeof body.notes === 'string' ? body.notes.trim() : '';
      const mode: 'conservative' | 'explorative' =
        body.mode === 'explorative' ? 'explorative' : 'conservative';

      if (!ALLOWED_MIME_TYPES.has(mimeType)) {
        res.status(400).json({
          error: 'Unsupported image format. Please upload a JPG, PNG, or WEBP photograph.',
        });
        return;
      }

      const cleanedBase64 = rawImage.replace(/^data:image\/[a-zA-Z0-9.+-]+;base64,/, '');
      if (!cleanedBase64 || cleanedBase64.length < 16) {
        res.status(400).json({ error: 'Missing or invalid image data.' });
        return;
      }

      if (cleanedBase64.length > MAX_BASE64_LENGTH) {
        res.status(413).json({
          error: 'Image file is too large. Please upload a smaller image (under 15 MB).',
        });
        return;
      }

      const sanitizedNotes = rawNotes.slice(0, MAX_NOTES_LENGTH);

      const ai = new GoogleGenAI({
        apiKey,
        httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
      });

      const rawJsonText = await callGeminiWithRetry(
        ai,
        cleanedBase64,
        mimeType,
        sanitizedNotes,
        mode,
      );

      let parsed: Record<string, unknown>;
      try {
        parsed = extractJsonText(rawJsonText);
      } catch {
        res.status(502).json({
          error: 'The model returned malformed JSON. Please retry the reconstruction.',
        });
        return;
      }

      const report = sanitizeForensicReport(parsed);

      res.status(200).json({
        report,
        mode,
        analyzedAt: new Date().toISOString(),
      });
    } catch (err) {
      const mapped = mapUpstreamError(err);
      res.status(mapped.status).json({ error: mapped.message });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = fs.existsSync(path.resolve(__dirname, 'index.html'))
      ? __dirname
      : path.resolve(__dirname, 'dist');
    if (fs.existsSync(distPath)) {
      app.use(express.static(distPath));
      app.get('*', (_req: Request, res: Response) => {
        res.sendFile(path.join(distPath, 'index.html'));
      });
    } else {
      console.warn(`Static build directory not found at ${distPath}. Run "npm run build" first.`);
    }
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`SceneTrace AI server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start SceneTrace AI server:', err);
  process.exit(1);
});
