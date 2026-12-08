// The Worker is bundled by Vite, which sets import.meta.env.DEV.
interface ImportMetaEnv {
  readonly DEV: boolean;
}
interface ImportMeta {
  readonly env: ImportMetaEnv;
}
