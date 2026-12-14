// Editor-independent parts of the extension, kept free of the `vscode`
// module so they can be tested with plain Node (`node --test`).

'use strict';

/** Characters that may follow the cursor on its line for a completion to
 *  be offered: whitespace and the closers VS Code inserts automatically. */
const CLOSERS = /^[\s)\]}>;,'"`]*$/;

/**
 * Whether to ask for a completion at this point.
 * @param {string} lineAfter text after the cursor on its line
 */
function shouldOffer(lineAfter) {
    return CLOSERS.test(lineAfter);
}

/**
 * The path sent to the model: `<workspace folder name>/<relative path>`,
 * the layout the training files used (`// file: my_app/lib/main.dart`).
 * @param {string} fsPath the file's path
 * @param {{name: string, fsPath: string} | undefined} folder its workspace folder
 */
function promptPath(fsPath, folder) {
    const norm = (p) => p.replace(/\\/g, '/');
    const file = norm(fsPath);
    if (folder) {
        const root = norm(folder.fsPath).replace(/\/+$/, '');
        if (file.startsWith(root + '/')) {
            return `${folder.name}/${file.slice(root.length + 1)}`;
        }
    }
    return file.split('/').pop() || 'untitled.dart';
}

/**
 * The last `maxChars` characters of the code before the cursor, cut at a
 * line start so the model never sees half a line at the top.
 * @param {string} before
 * @param {number} maxChars
 */
function trimContext(before, maxChars) {
    if (before.length <= maxChars) return before;
    const tail = before.slice(before.length - maxChars);
    const nl = tail.indexOf('\n');
    return nl >= 0 ? tail.slice(nl + 1) : tail;
}

/**
 * How to insert `text` at the cursor given what follows it on the line.
 * Returns `null` to drop the suggestion, `{replaceLine: false}` to insert
 * at the cursor, or `{replaceLine: true}` to replace the rest of the line
 * (when the completion already contains the closers after the cursor, as
 * in `foo(|)` → `foo(x, y)` with completion `x, y)`).
 * @param {string} text completion
 * @param {string} lineAfter text after the cursor on its line
 */
function placement(text, lineAfter) {
    if (!text || !text.trim()) return null;
    const closers = lineAfter.replace(/\s/g, '');
    if (!closers) return { replaceLine: false };
    // The closers must appear, in order, in the completion's first line.
    const first = text.split('\n')[0];
    let i = 0;
    for (const c of first) {
        if (i < closers.length && c === closers[i]) i++;
    }
    return i === closers.length ? { replaceLine: true } : null;
}

module.exports = { shouldOffer, promptPath, trimContext, placement };
