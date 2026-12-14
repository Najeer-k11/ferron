// node --test coder/vscode/

'use strict';

const test = require('node:test');
const assert = require('node:assert');
const { shouldOffer, promptPath, trimContext, placement } = require('./logic');

test('offers only at the end of a line or before closers', () => {
    assert.ok(shouldOffer(''));
    assert.ok(shouldOffer('   '));
    assert.ok(shouldOffer(')'));
    assert.ok(shouldOffer('));'));
    assert.ok(shouldOffer("')"));
    assert.ok(!shouldOffer('foo)'));
    assert.ok(!shouldOffer(' x'));
});

test('paths use the workspace folder name like the training data', () => {
    const folder = { name: 'apes', fsPath: '/home/u/Documents/apes' };
    assert.strictEqual(promptPath('/home/u/Documents/apes/lib/main.dart', folder), 'apes/lib/main.dart');
    assert.strictEqual(promptPath('/tmp/x/a.dart', folder), 'a.dart');
    assert.strictEqual(promptPath('/tmp/x/a.dart', undefined), 'a.dart');
    assert.strictEqual(promptPath('C:\\w\\app\\lib\\a.dart', { name: 'app', fsPath: 'C:\\w\\app\\' }), 'app/lib/a.dart');
});

test('context is cut at a line start', () => {
    assert.strictEqual(trimContext('abc', 10), 'abc');
    assert.strictEqual(trimContext('line one\nline two\nend', 12), 'end');
    assert.strictEqual(trimContext('aaaaaaaaaa', 4), 'aaaa');
});

test('placement respects the closers after the cursor', () => {
    assert.deepStrictEqual(placement('ate(() {});', ''), { replaceLine: false });
    assert.deepStrictEqual(placement('x, y)', ')'), { replaceLine: true });
    assert.deepStrictEqual(placement('x, y);', ');'), { replaceLine: true });
    assert.strictEqual(placement('x, y', ')'), null);
    assert.strictEqual(placement('', ''), null);
    assert.strictEqual(placement('  \n ', ''), null);
    // Only the first line counts for closers on the cursor's line.
    assert.strictEqual(placement('x\n)', ')'), null);
});
