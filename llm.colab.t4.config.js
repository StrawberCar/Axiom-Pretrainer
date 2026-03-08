/**
 * Colab T4 configuration tuned for 16GB RAM + low-friction training.
 * Use with: python training/train.py --config llm.colab.t4.config.js --device cuda
 */

module.exports = {
  model: {
    type: 'gpt',
    size: 'tiny',
    vocab_size: 32000,
    max_length: 512,
    layers: 4,
    heads: 4,
    dim: 256,
    dropout: 0.2,
  },

  training: {
    batch_size: 32,
    learning_rate: 0.0006,
    warmup_steps: 300,
    max_steps: 3000,
    eval_interval: 300,
    save_interval: 1000,
    optimizer: 'adamw',
    weight_decay: 0.01,
    gradient_clip: 1.0,
    mixed_precision: true,
    gradient_accumulation_steps: 1,
  },

  data: {
    train_path: 'data/raw/train.txt',
    val_path: 'data/raw/val.txt',
    max_length: 512,
    stride: 512,
    val_split: 0.1,
    shuffle: true,
  },

  tokenizer: {
    type: 'bpe',
    vocab_size: 32000,
    min_frequency: 2,
    special_tokens: ['<pad>', '<unk>', '<s>', '</s>'],
  },

  checkpoints: {
    save_total_limit: 3,
    save_on_interrupt: true,
    resume_from_checkpoint: null,
  },

  logging: {
    log_interval: 100,
    log_dir: 'logs',
    tensorboard: true,
    wandb: false,
  },

  // Keep empty in Colab to avoid external auth prompts by default.
  plugins: [],

  deployment: {
    huggingface: {
      repo_name: null,
      private: false,
    },
    replicate: {
      model_name: null,
    },
  },
};
