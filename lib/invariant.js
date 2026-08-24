//#region src/invariant.ts
const PACKAGE_NAME = "dsh-progressive-tools";
/** Cordis companion plugin name. */
const name = "progressive-tools-invariant";
/** Service required before the companion can reserve package ownership. */
const inject = ["invariants"];
/**
* No runtime invariant: the package owns no state or event relation. Its two
* registrations and assembly listener are ordinary Cordis effects, while
* ToolRuntime remains the sole visibility and execution authority.
*/
const install = () => {};
/** Register this package's invariant companion. */
const apply = (ctx) => Promise.resolve(ctx.invariants.register(PACKAGE_NAME, install));
//#endregion
export { apply, inject, name };
