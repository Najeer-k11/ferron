// Ferron Coder: inline code completions from a model running on this
// machine (the `serve` binary of the coder crate). Nothing leaves the
// computer: requests go to 127.0.0.1 only.

'use strict';

const vscode = require('vscode');
const http = require('http');
const { spawn } = require('child_process');
const { shouldOffer, promptPath, trimContext, placement } = require('./logic');

/** Characters of code before the cursor sent per request (the model sees
 *  about 100 lines; a little more lets the server pick what fits). */
const MAX_CONTEXT = 12000;

let status;
let server; // a server process this extension started
let online = false;

function config() {
    return vscode.workspace.getConfiguration('ferronCoder');
}

function serverUrl() {
    const url = new URL(config().get('serverUrl'));
    if (!['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname)) {
        throw new Error('ferronCoder.serverUrl must point to this machine');
    }
    return url;
}

/** A JSON request to the server; rejects on errors, aborts with `signal`. */
function request(method, path, body, signal, timeoutMs = 5000) {
    return new Promise((resolve, reject) => {
        const url = serverUrl();
        const data = body === undefined ? undefined : Buffer.from(JSON.stringify(body));
        const req = http.request(
            {
                host: url.hostname.replace(/^\[|\]$/g, ''),
                port: url.port || 80,
                path,
                method,
                headers: data
                    ? { 'Content-Type': 'application/json', 'Content-Length': data.length }
                    : {},
                signal,
                timeout: timeoutMs,
            },
            (res) => {
                const chunks = [];
                res.on('data', (c) => chunks.push(c));
                res.on('end', () => {
                    try {
                        const json = JSON.parse(Buffer.concat(chunks).toString('utf8'));
                        if (res.statusCode !== 200) reject(new Error(json.error || `HTTP ${res.statusCode}`));
                        else resolve(json);
                    } catch (e) {
                        reject(e);
                    }
                });
            },
        );
        req.on('timeout', () => req.destroy(new Error('timed out')));
        req.on('error', reject);
        if (data) req.write(data);
        req.end();
    });
}

function updateStatus(detail) {
    if (!status) return;
    const enabled = config().get('enabled');
    if (!enabled) {
        status.text = '$(circle-slash) Ferron';
        status.tooltip = 'Ferron Coder is off. Click to turn on.';
    } else if (online) {
        status.text = '$(sparkle) Ferron';
        status.tooltip = `Ferron Coder: ${detail || 'ready'}. Click to turn off.`;
    } else {
        status.text = '$(warning) Ferron';
        status.tooltip = `Ferron Coder: server not reachable at ${config().get('serverUrl')}` +
            (detail ? ` (${detail})` : '') + '. Start it with the coder `serve` binary.';
    }
}

async function checkHealth() {
    try {
        const h = await request('GET', '/health', undefined, undefined, 2000);
        online = true;
        updateStatus(h.model);
    } catch (e) {
        online = false;
        updateStatus(e.message);
    }
    return online;
}

/** Starts `ferronCoder.serverCommand` if set and no server answers. */
async function maybeStartServer(context) {
    if ((await checkHealth()) || server) return;
    const command = config().get('serverCommand');
    if (!command) return;
    // Its own process group, so stopping it also stops whatever the shell started.
    server = spawn(command, {
        shell: true,
        detached: process.platform !== 'win32',
        cwd: config().get('serverCwd') || undefined,
        stdio: 'ignore',
    });
    server.on('exit', () => {
        server = undefined;
        online = false;
        updateStatus('server exited');
    });
    context.subscriptions.push({ dispose: stopServer });
    // The model takes a moment to load.
    for (let i = 0; i < 20 && !(await checkHealth()); i++) {
        await new Promise((r) => setTimeout(r, 500));
    }
}

const sleep = (ms, token) =>
    new Promise((resolve) => {
        const t = setTimeout(resolve, ms);
        token.onCancellationRequested(() => {
            clearTimeout(t);
            resolve();
        });
    });

const provider = {
    async provideInlineCompletionItems(document, position, _context, token) {
        const cfg = config();
        if (!cfg.get('enabled')) return;
        const lineAfter = document.lineAt(position.line).text.slice(position.character);
        if (!shouldOffer(lineAfter)) return;

        // Wait for a pause in typing; VS Code cancels this call on the next key.
        await sleep(cfg.get('debounceMs'), token);
        if (token.isCancellationRequested) return;

        const before = trimContext(
            document.getText(new vscode.Range(new vscode.Position(0, 0), position)),
            MAX_CONTEXT,
        );
        const folder = vscode.workspace.getWorkspaceFolder(document.uri);
        const abort = new AbortController();
        const sub = token.onCancellationRequested(() => abort.abort());
        let answer;
        try {
            answer = await request(
                'POST',
                '/complete',
                {
                    path: promptPath(document.uri.fsPath, folder && { name: folder.name, fsPath: folder.uri.fsPath }),
                    before,
                    max_lines: cfg.get('maxLines'),
                },
                abort.signal,
            );
            if (!online) {
                online = true;
                updateStatus();
            }
        } catch (e) {
            if (!token.isCancellationRequested && online) {
                online = false;
                updateStatus(e.message);
            }
            return;
        } finally {
            sub.dispose();
        }
        if (token.isCancellationRequested || answer.confidence === null) return;
        if (answer.confidence < cfg.get('minConfidence')) return;
        const how = placement(answer.text, lineAfter);
        if (!how) return;
        const range = how.replaceLine
            ? new vscode.Range(position, document.lineAt(position.line).range.end)
            : new vscode.Range(position, position);
        return [new vscode.InlineCompletionItem(answer.text, range)];
    },
};

function activate(context) {
    status = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 100);
    status.command = 'ferronCoder.toggle';
    status.show();
    context.subscriptions.push(status);

    context.subscriptions.push(
        vscode.commands.registerCommand('ferronCoder.toggle', async () => {
            const cfg = config();
            await cfg.update('enabled', !cfg.get('enabled'), vscode.ConfigurationTarget.Global);
            await checkHealth();
        }),
        vscode.commands.registerCommand('ferronCoder.checkServer', async () => {
            const ok = await checkHealth();
            vscode.window.showInformationMessage(
                ok ? `Ferron Coder: ${status.tooltip}` : `Ferron Coder: no server at ${config().get('serverUrl')}`,
            );
        }),
        vscode.languages.registerInlineCompletionItemProvider(
            config().get('languages').map((language) => ({ language })),
            provider,
        ),
        vscode.workspace.onDidChangeConfiguration((e) => {
            if (e.affectsConfiguration('ferronCoder')) checkHealth();
        }),
    );
    updateStatus();
    maybeStartServer(context).catch(() => checkHealth());
}

function stopServer() {
    if (!server) return;
    try {
        if (process.platform === 'win32') server.kill();
        else process.kill(-server.pid, 'SIGTERM');
    } catch {
        // already gone
    }
    server = undefined;
}

function deactivate() {
    stopServer();
}

module.exports = { activate, deactivate };
