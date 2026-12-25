import { createHandler } from "./handler.js";

const handle = createHandler();

export default {
  fetch(request, env, ctx) {
    return handle(request, env, ctx);
  },
};
