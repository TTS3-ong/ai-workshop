/** Datasets the user can download from inside the app (Data step). */
export interface DownloadableDataset {
  key: string;
  name: string;
  url: string;
  approxBytes: number;
  blurb: string;
  license: string;
}

export const DOWNLOADABLE: DownloadableDataset[] = [
  {
    key: 'tinystories',
    name: 'TinyStories (sample)',
    url: 'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt',
    approxBytes: 22_000_000,
    blurb: 'Short, simple stories written to train small language models.',
    license: 'CDLA-Sharing-1.0',
  },
];
