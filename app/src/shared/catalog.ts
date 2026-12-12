/** Datasets the user can download from inside the app (Data step, and conversations for fine-tuning). */
export interface DownloadableDataset {
  key: string;
  name: string;
  url: string;
  approxBytes: number;
  blurb: string;
  license: string;
  /** Folder in the engine's data directory: text for pretraining, or conversations. */
  folder: 'datasets' | 'chat';
  ext: '.txt' | '.jsonl';
}

export const DOWNLOADABLE: DownloadableDataset[] = [
  {
    key: 'tinystories',
    name: 'TinyStories (sample)',
    url: 'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt',
    approxBytes: 22_000_000,
    blurb: 'Short, simple stories written to train small language models.',
    license: 'CDLA-Sharing-1.0',
    folder: 'datasets',
    ext: '.txt',
  },
  {
    key: 'dolly',
    name: 'Dolly 15k (instructions and answers)',
    url: 'https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl',
    approxBytes: 13_100_000,
    blurb: 'About 15,000 questions and instructions with answers, written by people.',
    license: 'CC BY-SA 3.0',
    folder: 'chat',
    ext: '.jsonl',
  },
];
