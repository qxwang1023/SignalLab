'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const suite = require('./suite.js');

for (const item of suite.TESTS) {
  test(item.name, () => {
    item.fn();
  });
}
